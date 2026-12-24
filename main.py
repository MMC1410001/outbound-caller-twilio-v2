# main.py
import json
import logging
import os
import uuid
import threading
import asyncio
import sys
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from livekit import api
from livekit.agents import WorkerOptions, cli

from shared_utils import (
    LIVEKIT_API_KEY,
    LIVEKIT_API_SECRET,
    MONGO_DB,
    _utc_iso,
    load_config,
    save_config,
)
from database import mongo_client, scheduler, process_batch_task
from agent1 import entrypoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("twilio")

# ---------------- FastAPI app for token generation ----------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/getToken")
def get_token(identity: Optional[str] = None, name: str = "User", room: Optional[str] = None):
    identity = identity or f"user-{uuid.uuid4()}"
    room_name = room or f"room-{uuid.uuid4().hex[:8]}"

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    return {"room": room_name, "token": jwt}

@app.post("/call-route")
async def call_route_endpoint(request: Request):
    try:
        body = await request.body()
        data = await request.json() if body else {}
        if not data:
            return JSONResponse({"success": False, "error": "Request body is required"}, status_code=400)
        
        sip_trunk_id = data.get("sip_trunk_id") or data.get("sipTrunkId")
        phone_numbers = data.get("phone_numbers") or data.get("phoneNumbers")
        scheduled_at_str = data.get("scheduled_at")
        
        logger.info(f"DEBUG: Incoming payload keys: {list(data.keys())}")
        logger.info(f"DEBUG: scheduled_at_str value: {scheduled_at_str}")
        
        # Validate input
        if not phone_numbers:
            return JSONResponse({"success": False, "error": "phone_numbers/phone_number required"}, status_code=400)

        # Normalize single/multiple
        target_numbers = []
        recipients_data = []
        is_batch = False
        
        # 1. Check for 'recipients' list (structured objects with phone & name)
        if data.get("recipients"):
            raw_recipients = data.get("recipients")
            if isinstance(raw_recipients, list):
                recipients_data = raw_recipients
                is_batch = True
        
        # 2. Check for 'phone_numbers' (simple list or string)
        elif isinstance(phone_numbers, list):
            # If names provided as parallel list (unlikely but possible) or valid dicts? 
            # Assuming simple list of strings for backward compat
            recipients_data = [{"phone": p, "name": data.get("name")} for p in phone_numbers]
            is_batch = True
            
        # 3. Check for single 'phone_number'
        elif isinstance(phone_numbers, str):
             recipients_data = [{"phone": phone_numbers, "name": data.get("name")}]
             
        elif data.get("phone_number"):
             recipients_data = [{"phone": data.get("phone_number"), "name": data.get("name")}]
             
        # Normalize target_numbers to be passed to route/db
        # We'll pass the list of dicts directly
        target_list = recipients_data
        
        # DB Setup (Safe)
        db = None
        batches_collection = None
        try:
            if mongo_client is not None:
                mongo_client.admin.command('ismaster') 
                db = mongo_client[MONGO_DB]
                batches_collection = db["call_batches"]
        except Exception as e:
            logger.warning(f"⚠️ MongoDB unreachable: {e}")

        batch_id = str(uuid.uuid4())
        created_at = _utc_iso()
        
        # Initial DB Record
        status = "scheduled" if scheduled_at_str else "in_progress"
        batch_doc = {
            "batch_id": batch_id,
            "name": data.get("name", f"{'Batch' if is_batch else 'Call'} {created_at}"),
            "type": "batch" if is_batch else "single",
            "status": status,
            "recipient_count": len(target_list),
            "created_at": created_at,
            "recipients": target_list,
            "scheduled_at": scheduled_at_str
        }
        
        if batches_collection is not None:
            try:
                batches_collection.insert_one(batch_doc)
            except Exception as e:
                logger.error(f"Failed to insert batch: {e}")

        # --- A. Scheduled Execution ---
        if scheduled_at_str:
            if not scheduler:
                return JSONResponse({"success": False, "error": "Scheduler not available"}, status_code=500)
            
            run_date = datetime.fromisoformat(scheduled_at_str.replace("Z", "+00:00"))
            
            scheduler.add_job(
                process_batch_task, 
                'date', 
                run_date=run_date, 
                args=[batch_id, target_list, sip_trunk_id, data.get("max_concurrent", 5), data.get("delay_between_batches", 0.5), data.get("name")],
                id=batch_id,
                replace_existing=True
            )
            
            logger.info(f"✅ Scheduled batch {batch_id} for {run_date}")
            return JSONResponse({
                "success": True, 
                "message": f"Call scheduled for {run_date}",
                "batch_id": batch_id
            })

        # --- B. Immediate Execution ---
        from route import make_multiple_outbound_calls, make_outbound_call
        import concurrent.futures

        # user_name_to_pass = data.get("name")
        # logger.info(f"TRACE: main.py call-route name: {user_name_to_pass}")
        # Single Call
        if not is_batch and len(target_list) == 1:
            item = target_list[0]
            phone = item.get("phone") or item.get("phone_number")
            p_name = item.get("name") or data.get("name")
            try:
                loop = asyncio.get_running_loop()
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, make_outbound_call(phone, sip_trunk_id, p_name))
                    participant = future.result(timeout=30)
            except RuntimeError:
                participant = asyncio.run(make_outbound_call(phone, sip_trunk_id, p_name))

            if participant:
                if batches_collection is not None:
                    try:
                        batches_collection.update_one({"batch_id": batch_id}, {"$set": {"status": "completed", "completed_at": _utc_iso(), "sip_call_id": participant.sip_call_id}})
                    except Exception as e:
                        logger.error(f"Failed to update single call status: {e}")
                
                return JSONResponse({
                    "success": True,
                    "message": "Call initiated",
                    "data": {"sip_call_id": participant.sip_call_id}
                })
            else:
                if batches_collection is not None:
                    try:
                        batches_collection.update_one({"batch_id": batch_id}, {"$set": {"status": "failed"}})
                    except:
                        pass
                return JSONResponse({"success": False, "error": "Call failed"}, status_code=500)

        # Batch Call
        else:
            max_concurrent = data.get("max_concurrent", 5)
            delay = data.get("delay_between_batches", 0.5)
            
            try:
                loop = asyncio.get_running_loop()
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(
                        asyncio.run, 
                        make_multiple_outbound_calls(target_list, sip_trunk_id, max_concurrent, delay, data.get("name"))
                    )
                    results = future.result(timeout=300)
            except RuntimeError:
                results = asyncio.run(
                    make_multiple_outbound_calls(target_list, sip_trunk_id, max_concurrent, delay, data.get("name"))
                )
            
            # Update DB
            if batches_collection is not None:
                successful = [r for r in results if r.get("success")]
                batches_collection.update_one(
                    {"batch_id": batch_id},
                    {"$set": {
                        "status": "completed",
                        "success_count": len(successful),
                        "fail_count": len(results) - len(successful)
                    }}
                )

            return JSONResponse({
                "success": True,
                "message": f"Processed {len(results)} calls",
                "results": results
            })

    except Exception as e:
        logger.error(f"[Call-Route] Error: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/recordings")
def get_recordings(batch_id: Optional[str] = None, limit: int = 100):
    """
    Fetch recordings from MongoDB, optionally filtered by batch_id
    
    Query Parameters:
    - batch_id: Optional filter to get recordings for a specific batch
    - limit: Maximum number of recordings to return (default: 100)
    
    Returns:
    {
        "success": true,
        "count": 10,
        "recordings": [
            {
                "session_id": "...",
                "batch_id": "...",
                "room": {...},
                "sip": {...},
                "transcript": [...],
                "duration": {...},
                "started_at": "...",
                "ended_at": "..."
            }
        ]
    }
    
    Examples:
    - GET /recordings - Get all recordings (up to 100)
    - GET /recordings?batch_id=abc123 - Get recordings for specific batch
    - GET /recordings?limit=50 - Get latest 50 recordings
    """
    try:
        db = mongo_client[MONGO_DB]
        collection = db[MONGO_COLLECTION]
        
        # Build query filter
        query_filter = {}
        if batch_id:
            query_filter["batch_id"] = batch_id
            logger.info(f"[Recordings] Fetching recordings for batch_id: {batch_id}")
        else:
            logger.info("[Recordings] Fetching all recordings")
        
        # Fetch recordings, sorted by most recent first
        recordings = list(
            collection.find(query_filter, {"_id": 0})
            .sort("started_at", -1)
            .limit(limit)
        )
        
        logger.info(f"[Recordings] Found {len(recordings)} recordings")
        
        return JSONResponse({
            "success": True,
            "count": len(recordings),
            "recordings": recordings
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"[Recordings] Error fetching recordings: {e}")
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)

@app.get("/batches")
def get_batches():
    try:
        db = mongo_client[MONGO_DB]
        batches = list(db["call_batches"].find({}, {"_id": 0}).sort("created_at", -1))
        return {"success": True, "batches": batches}
    except Exception as e:
        logger.error(f"Error fetching batches: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/list-trunks")
async def list_trunks_endpoint():
    """Endpoint to list all available SIP trunks"""
    try:
        from route import list_trunks
        
        trunks = list_trunks()
        if asyncio.iscoroutine(trunks):
            trunks = await trunks
        
        trunk_list = []
        for trunk in trunks:
            caller_id = None
            if hasattr(trunk, 'outbound_number') and trunk.outbound_number:
                caller_id = trunk.outbound_number[0] if isinstance(trunk.outbound_number, list) else trunk.outbound_number
            elif hasattr(trunk, 'numbers') and trunk.numbers:
                caller_id = trunk.numbers[0] if isinstance(trunk.numbers, list) else trunk.numbers
            
            trunk_list.append({
                "name": trunk.name,
                "id": trunk.sip_trunk_id,
                "outbound_address": trunk.outbound_address,
                "caller_id": caller_id
            })
        
        return JSONResponse({
            "success": True,
            "trunks": trunk_list
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error in list-trunks endpoint: {e}")
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)

@app.get("/config")
def get_config():
    return load_config()

@app.post("/config")
async def update_config(request: Request):
    config_update = await request.json()
    current_config = load_config()

    # Update only the keys present in the incoming request
    for key, value in config_update.items():
        current_config[key] = value
    save_config(current_config)
    return {"status": "updated", "new_config": current_config}

def run_api():
    """Start the FastAPI app on a browser-safe HTTP port."""
    port = int(os.getenv("FLASK_PORT", 8044))
    logger.info(f"Starting FastAPI server on port {port} (FLASK_PORT env: {os.getenv('FLASK_PORT', 'not set, using default 8044')})")
    try:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=port)
    except ImportError:
        logger.error("uvicorn is required to run the FastAPI server.")
        raise

if __name__ == "__main__":
    if not any(arg in {"download-files", "download_files"} for arg in sys.argv[1:]):
        threading.Thread(target=run_api, daemon=True).start()

    room_name = os.getenv("ROOM_NAME", "common-acmevoice-room")
    agent_identity = os.getenv("AGENT_IDENTITY", f"common-acmevoice-{uuid.uuid4().hex[:8]}")

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="twilio-out-dev"
        )
    )
