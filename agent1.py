# agent.py
import asyncio
import json
import logging
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
from livekit.agents import JobContext, Agent, RoomInputOptions
from livekit.agents.voice import AgentSession
from livekit.plugins import elevenlabs, silero, openai, noise_cancellation, google, deepgram, groq
from livekit import rtc
# from web_search import web_search

from shared_utils import (
    NON_ANSWER_STATUSES,
    UserData,
    load_config,
    get_config_for_room,
    _utcnow,
    _utc_iso,
    end_call_tool,
    maybe_send_whatsapp,
    hangup_call,
)
from database import save_session_to_mongo
from rag_tools import search_knowledge_base
from booking_tool import book_calendly_appointment, cancel_calendly_appointment

logger = logging.getLogger("twilio")
load_dotenv()
# ----------------- Load YAML Prompt -----------------
PROMPT_TEXT = Path(__file__).with_name("prompt.yaml").read_text(encoding="utf-8")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=PROMPT_TEXT)

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_BASE_URL = os.getenv("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io/v1")

with open("assistant_config.json", "r") as f:
    config = json.load(f)

tts_kwargs = {
        "api_key": ELEVENLABS_API_KEY,
        "base_url": ELEVENLABS_BASE_URL,
        "model": "eleven_flash_v2_5",
        "voice_id": config["voice_id"],
        "voice_settings": elevenlabs.VoiceSettings(
            stability=config["stability"],
            similarity_boost=config["similarity_boost"],
            speed=config["speed"],
        ),
        "auto_mode": True,
    }

# ----------------- Acmevoice Agent -----------------
class AcmevoiceAgent(Agent):
    def __init__(self, config=None) -> None:
        
        if config is None:
            config = load_config()
        self.config = config
        
        # Use config prompt when provided; fall back to bundled prompt file
        instructions = config.get("prompt") or PROMPT_TEXT
        # guardrails = config.get('guardrails', SYSTEM_GUARDRAILS)
        
        # if guardrails:
        #     instructions += f"\n\nGuardrails:\n{guardrails}"

        # instructions += (
        #     "\n\nIMPORTANT: Do not guess. Use the knowledge base tool for factual questions."
        #     # "\n\nIMPORTANT: After greetings wait for 2 secs, if user says No Wrong Number/Denies and claims to be another person."
        #     # "\n1. FIRST say out loud: 'Oh, I am really very sorry.'"
        #     # "\n2. Wait 1 second"
        #     # "\n3. THEN call the 'end_call_tool' to hang up the call."
        #     # "\nThe apology MUST be spoken before the tool is called. Do not skip this step."
        # ) 

        instructions += (
            "\n\nRESPONSE LATENCY: Keep replies very short (1-2 sentences). Use the knowledge base tool only when the user asks a factual or product-related question; answer greetings, yes/no, and simple acknowledgments directly without calling tools."
            "\n\n WRONG NUMBER PROTOCOL:"
            "\n ONLY trigger this if the user explicitly states they are NOT the person you're calling for."
            "\n Examples of wrong number responses:"
            "\n- 'Wrong number'"
            "\n- 'I'm not [Name]'"
            "\n- 'You have the wrong person'"
            "\n- 'This isn't [Name]'"
            "\n\nIF AND ONLY IF user indicates wrong number:"
            "\n1. Immediately say: 'Oh, sorry for the confusion.'"
            "\n2. Wait 2 seconds"
            "\n3. Call the 'end_call_tool' to end the call only after you have apologized"
            "\n\n DO NOT trigger this protocol for:"
            "\n- Silence or no response"
            "\n- 'Not interested' or similar rejections"
            "\n- Questions about who's calling"
            "\n- Any response that doesn't explicitly deny being the target person")

        
        super().__init__(
            instructions=instructions,
            # tools=[end_call_tool, search_knowledge_base, web_search],
            tools=[
                end_call_tool,
                search_knowledge_base,
                book_calendly_appointment,
                cancel_calendly_appointment,
            ],
            stt=deepgram.STT(model="nova-3", language="multi"),
            # llm=google.LLM(model="gemini-2.5-flash"),
            # llm=groq.LLM(model="llama-3.1-8b-instant"),
            # llm=openai.realtime.RealtimeModel(modalities=["text"]),
            llm=openai.LLM(model="gpt-4o"),
            tts=elevenlabs.TTS(**tts_kwargs),
            # VAD tuned for lower latency: shorter silence before end-of-turn
            vad=silero.VAD.load(
                min_speech_duration=0.25,      # ~250ms speech before activation (faster lock-on)
                min_silence_duration=0.45,    # 450ms silence = end of turn (reduced from 0.6)
                activation_threshold=0.6,     # higher bar to avoid noise-triggered starts
                prefix_padding_duration=0.3,  # small pre-roll for smoother transcripts
            ),
        )

    def _cancel_no_response_task(self) -> None:
        task = self.session.userdata.no_response_task
        if task and not task.done():
            task.cancel()
        self.session.userdata.no_response_task = None

    async def _start_no_response_watchdog(self) -> None:
        ud = self.session.userdata
        timeout = float(self.config.get("whatsapp_no_response_timeout_sec", 0) or 0)
        if timeout <= 0:
            return

        self._cancel_no_response_task()

        async def _watch():
            try:
                await asyncio.sleep(timeout)
            except asyncio.CancelledError:
                return
            if not ud.user_responded:
                await maybe_send_whatsapp(self.session, reason="no_response_timeout")

        ud.no_response_task = asyncio.create_task(_watch())

    async def on_enter(self) -> None:
        # Check if greeting was already sent
        if self.session.userdata.greeted:
            logger.info("Greeting already sent, skipping on_enter greeting")
            return

        chat_ctx = self.chat_ctx.copy()
        if not any(i.role == "system" for i in chat_ctx.items):
            # Seed session with the main prompt if no system message exists yet
            chat_ctx.add_message(role="system", content=PROMPT_TEXT)
            await self.update_chat_ctx(chat_ctx)

        # Give STT a moment to initialize (reduced for faster first response)
        await asyncio.sleep(0.3)
        logger.info("STT initialization delay completed")

        # For SIP calls, wait for the call to be answered before greeting
        sip_attrs = self.session.userdata.sip_attrs or {}
        is_sip_call = bool(sip_attrs.get("sip.callID"))
        
        if is_sip_call:
            logger.info("SIP call detected, waiting for call to be answered before greeting...")
            call_answered = await self._wait_for_sip_call_answered(timeout=8.0)
            if call_answered:
                logger.info("✅ SIP call answered, proceeding with greeting")
                await asyncio.sleep(0.2)
            else:
                logger.warning("⚠️ SIP call not answered within timeout, greeting anyway")
                await asyncio.sleep(0.3)

        user_name = self.session.userdata.user_name
        logger.info(f"DEBUG: on_enter user_name: {user_name}")
        
        if user_name:
            chat_ctx.add_message(role="system", content=f"The user's name is {user_name}.")
            await self.update_chat_ctx(chat_ctx)

        greet = f"Hello am I speaking to {user_name}?" if user_name else "Hello?"
        try:
            await self.session.say(greet)
            chat_ctx.add_message(role="assistant", content=greet)
            await self.update_chat_ctx(chat_ctx)
            self.session.userdata.greeted = True
            self.session.userdata.greeted_at_dt = _utcnow()
            logger.info("Initial greeting sent successfully")
            await self._start_no_response_watchdog()
        except RuntimeError as e:
            if "AgentSession is closing" in str(e) or "cannot use say()" in str(e):
                logger.warning("Session already closing, skipping greeting: %s", e)
                return
            raise
        except Exception as e:
            logger.error(f"Error sending greeting: {e}", exc_info=True)

    async def _wait_for_sip_call_answered(self, timeout: float = 15.0) -> bool:
        """Wait for SIP call to be answered before greeting"""
        sip_attrs = self.session.userdata.sip_attrs or {}
        call_status = sip_attrs.get("sip.callStatus", "").lower()
        
        if call_status in ["answered", "in-progress", "connected", "active"]:
            logger.info(f"Call already answered (status: {call_status})")
            return True
        
        sip_call_answered = self.session.userdata.sip_call_answered
        if sip_call_answered:
            try:
                await asyncio.wait_for(sip_call_answered.wait(), timeout=timeout)
                logger.info("✅ SIP call answered event received - call is active")
                return True
            except asyncio.TimeoutError:
                logger.warning(f"Timeout waiting for SIP call answered event ({timeout}s)")
        
        import time
        start_time = time.time()
        poll_interval = 0.2
        while (time.time() - start_time) < timeout:
            sip_attrs = self.session.userdata.sip_attrs or {}
            call_status = sip_attrs.get("sip.callStatus", "").lower()
            
            if call_status in ["answered", "in-progress", "connected", "active"]:
                logger.info(f"✅ Call answered (status: {call_status})")
                return True
            
            if sip_call_answered and sip_call_answered.is_set():
                logger.info("✅ SIP call answered (event detected during polling)")
                return True
            
            await asyncio.sleep(poll_interval)
        
        logger.warning(f"⚠️ Timeout waiting for SIP call to be answered ({timeout}s)")
        sip_attrs = self.session.userdata.sip_attrs or {}
        call_status = sip_attrs.get("sip.callStatus", "").lower()
        if call_status in ["answered", "in-progress", "connected", "active"]:
            logger.info(f"✅ Call answered (final check: {call_status})")
            return True
        
        return False

    async def on_transcript(self, segment) -> None:
        ud = self.session.userdata
        transcript_text = (segment.text or "").strip()

        if transcript_text:
            ud.last_user_transcript = transcript_text
            if ud.greeted_at_dt and not ud.user_responded:
                ud.user_responded = True
                self._cancel_no_response_task()

        try:
            await super().on_transcript(segment)
        except asyncio.CancelledError:
            logger.warning("on_transcript cancelled, cleaning up")
            raise
        except Exception as e:
            logger.error(f"Error in on_transcript: {e}")
            raise

# ----------------- Entrypoint -----------------
async def entrypoint(ctx: JobContext):
    # Initialize variables that need to be accessible in finally block
    room_disconnected = None
    session = None
    shutdown_hook = None
    
    try:
        await ctx.connect()

        # Load correct config (playground or saved)
        config = get_config_for_room(ctx.room.name)
        
        # Google GenAI rejects single-turn requests without a user role; disable
        # preemptive generation so we only call the LLM after user input.
        session = AgentSession[UserData](
            userdata=UserData(ctx=ctx, config=config),
            preemptive_generation=False,
            user_away_timeout=10.0,
            # Let short acks like “yes” interrupt, but require a bit of voiced audio
            min_interruption_words=0,
            min_interruption_duration=2.8,  # ~350ms speech before interrupting
        )
        session.userdata.started_at_dt = _utcnow()
        session.userdata.started_at = _utc_iso(session.userdata.started_at_dt)

        participant = await ctx.wait_for_participant()

        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            session.userdata.sip_attrs = dict(participant.attributes or {})
            logger.info(f"[SIP:init] {session.userdata.sip_attrs}")
            
            # Extract name and phone from metadata
            metadata = ctx.job.metadata
            logger.info(f"DEBUG: Job Metadata: {metadata}")
            if metadata:
                try:
                    import json
                    data = json.loads(metadata)
                    session.userdata.user_name = data.get("name")
                    logger.info(f"Extracted name from metadata: {session.userdata.user_name}")
                except Exception:
                    # Fallback for old simple phone_number metadata
                    pass
            
            def g(k): return session.userdata.sip_attrs.get(k)
            logger.info(
                "[SIP:init] phoneNumber=%s | callID=%s | callStatus=%s | trunkID=%s | trunkPhoneNumber=%s | ruleID=%s",
                g("sip.phoneNumber"), g("sip.callID"), g("sip.callStatus"),
                g("sip.trunkID"), g("sip.trunkPhoneNumber"), g("sip.ruleID"),
            )
        else:
            logger.info(f"[SIP:init] First participant is not SIP (kind={participant.kind}); attributes={participant.attributes}")

        # Event to track when SIP call is answered
        sip_call_answered = asyncio.Event()
        session.userdata.sip_call_answered = sip_call_answered

        def schedule_whatsapp(reason: str) -> None:
            try:
                loop = asyncio.get_event_loop()
                loop.create_task(maybe_send_whatsapp(session, reason=reason))
            except Exception as e:
                logger.warning(f"Could not schedule WhatsApp send: {e}")
        
        @ctx.room.on("participant_attributes_changed")
        def on_attrs_changed(changed_attributes: dict, p: rtc.Participant):
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                session.userdata.sip_attrs.update(changed_attributes or {})
                call_status = changed_attributes.get("sip.callStatus", "").lower()
                session.userdata.last_call_status = call_status or None
                logger.info(f"[SIP:update] changed={changed_attributes} | callStatus={call_status}")

                if call_status in NON_ANSWER_STATUSES:
                    schedule_whatsapp(f"call_status:{call_status}")
                
                if call_status in ["answered", "in-progress", "connected", "active"]:
                    if sip_call_answered and not sip_call_answered.is_set():
                        logger.info(f"✅ SIP call answered! (status: {call_status})")
                        sip_call_answered.set()
        
        @ctx.room.on("track_published")
        def on_track_published(publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant):
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                if publication.kind == rtc.TrackKind.KIND_AUDIO:
                    if sip_call_answered and not sip_call_answered.is_set():
                        logger.info("✅ SIP participant published audio track - call is answered")
                        sip_call_answered.set()
                    
                    async def subscribe_track():
                        try:
                            await publication.set_subscribed(True)
                            track = await publication.track
                            if track:
                                logger.info("✅ Subscribed to SIP participant audio track")
                        except Exception as e:
                            logger.warning(f"Could not subscribe to audio track: {e}")
                    
                    try:
                        loop = asyncio.get_event_loop()
                        loop.create_task(subscribe_track())
                    except Exception as e:
                        logger.warning(f"Could not schedule track subscription: {e}")
        
        @ctx.room.on("track_subscribed")
        def on_track_subscribed(track: rtc.Track, publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant):
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                if track.kind == rtc.TrackKind.KIND_AUDIO:
                    if sip_call_answered and not sip_call_answered.is_set():
                        logger.info("✅ SIP participant audio track subscribed - call is answered")
                        sip_call_answered.set()

        # Create an event to track when room disconnects
        room_disconnected = asyncio.Event()

        @ctx.room.on("disconnected")
        def on_room_disconnected(reason: str):
            logger.info(f"🔌 Agent received 'disconnected' event, reason: {reason}")
            session.userdata.disconnect_reason = reason
            room_disconnected.set()

        async def shutdown_hook(reason: str):
            logger.info(f"Shutdown hook triggered, reason: {reason}")
            try:
                inserted_id = save_session_to_mongo(session, ctx.room.name)
                if inserted_id:
                    logger.info(f"Saved session to MongoDB, _id: {inserted_id}")
            except Exception as e:
                logger.error(f"Failed to save session to MongoDB: {e}")

        ctx.add_shutdown_callback(shutdown_hook)

        async def ensure_audio_subscription():
            """Ensure we're subscribed to SIP participant audio tracks"""
            try:
                for participant in ctx.room.remote_participants.values():
                    if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                        for publication in participant.track_publications.values():
                            if publication.kind == rtc.TrackKind.KIND_AUDIO:
                                if not publication.is_subscribed:
                                    try:
                                        await publication.set_subscribed(True)
                                        logger.info(f"✅ Subscribed to audio track from SIP participant {participant.identity}")
                                    except Exception as e:
                                        logger.warning(f"Could not subscribe to audio track: {e}")
            except Exception as e:
                logger.warning(f"Error ensuring audio subscription: {e}")
        
        # Handle user inactivity
        inactivity_task: asyncio.Task | None = None
        async def user_presence_check():
            """Check user presence, then hangup if no response"""
            try:
                logger.info("[Inactivity] User idle - first check")
                await session.say("Hello? Are you still there?", allow_interruptions=True)
                await asyncio.sleep(10)
                
                logger.info("[Inactivity] User still idle - second check")
                await session.say("Hello....?", allow_interruptions=True)
                await asyncio.sleep(2)
                
                logger.info("[Inactivity] No response - hanging up call")
                await hangup_call(ctx)
                
            except asyncio.CancelledError:
                logger.info("[Inactivity] User returned - cancelled check")
        
        @session.on("user_state_changed")
        def on_user_state_changed(ev):
            nonlocal inactivity_task
            
            if ev.new_state == "away":
                logger.info(f"[UserState] User went away (idle for)")
                inactivity_task = asyncio.create_task(user_presence_check())
                return
            
            if inactivity_task is not None:
                logger.info(f"[UserState] User is back ({ev.new_state}), cancelling inactivity check")
                inactivity_task.cancel()
                inactivity_task = None
        
        # Start the session
        # For SIP outbound: don't close session on participant "disconnect" during ringing
        # (avoids session closing before call is answered, then greeting failing with say())
        is_sip = participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
        await session.start(
            agent=AcmevoiceAgent(config=config),
            room=ctx.room,
            room_input_options=RoomInputOptions(
                noise_cancellation=noise_cancellation.BVCTelephony(),
                close_on_disconnect=not is_sip,
            ),
        )
        
        # Ensure audio subscription after session starts
        await ensure_audio_subscription()
        
        logger.info("✅ Session started, waiting for user interaction")
        
        # Keep the entrypoint alive until room disconnects or is cancelled
        try:
            await room_disconnected.wait()
            logger.info("Room disconnected, cleaning up session")

            if session.userdata.no_response_task and not session.userdata.no_response_task.done():
                session.userdata.no_response_task.cancel()

            # send_on_hangup = bool(
            #     (session.userdata.config or {}).get("whatsapp_send_on_hangup_after_pickup", True)
            # )
            # if not session.userdata.user_responded or send_on_hangup:
            #     reason = session.userdata.disconnect_reason or "hangup"
            #     await maybe_send_whatsapp(session, reason=f"hangup:{reason}")
        except asyncio.CancelledError:
            logger.warning("Entrypoint cancelled while waiting for room disconnect")
            raise
    except asyncio.CancelledError:
        logger.warning("Entrypoint cancelled")
        raise
    except Exception as e:
        logger.error(f"Error in entrypoint: {e}")
        raise
    finally:
        if session is not None and shutdown_hook is not None:
            if room_disconnected is None or not room_disconnected.is_set():
                try:
                    await shutdown_hook("entrypoint finally block (error cleanup)")
                except Exception as e:
                    logger.error(f"Error in finally block shutdown hook: {e}")
