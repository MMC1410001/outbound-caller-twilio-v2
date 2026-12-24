# database.py
import logging
import uuid
import time
import asyncio
import os
from typing import Optional, List
from pymongo import MongoClient
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.jobstores.mongodb import MongoDBJobStore
from pytz import utc

from shared_utils import (
    MONGO_URI,
    MONGO_DB,
    MONGO_COLLECTION,
    MONGO_HOST,
    _utcnow,
    _utc_iso,
    _hms,
    _build_transcript_from_history,
    UserData,
)

logger = logging.getLogger("twilio")

# Global clients
mongo_client = None
scheduler = None

# Retry logic for MongoDB connection
max_retries = 1
for attempt in range(max_retries):
    try:
        logger.info(f"Connecting to MongoDB (Attempt {attempt+1}/{max_retries})...")
        # Increased timeout to 30s
        mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=30000, connectTimeoutMS=30000)
        # Test connection on startup
        mongo_client.admin.command('ismaster')
        logger.info(f"✅ Successfully connected to MongoDB at {MONGO_HOST}")
        
        # Initialize Scheduler with MongoDB persistence
        jobstores = {
            'default': MongoDBJobStore(client=mongo_client, database=MONGO_DB, collection='scheduled_jobs')
        }
        scheduler = BackgroundScheduler(jobstores=jobstores, timezone=utc)
        scheduler.start()
        logger.info("✅ APScheduler started with MongoDBJobStore")
        break # Success
    except Exception as e:
        logger.warning(f"⚠️ Connection attempt {attempt+1} failed: {e}")
        if attempt < max_retries - 1:
            time.sleep(2) # Wait before retry
        else:
            logger.error(f"❌ Failed to connect to MongoDB after {max_retries} attempts. Scheduler disabled.")

def save_session_to_mongo(session, room_name: str) -> Optional[str]:
    """Persist transcripts + SIP attributes including duration."""
    try:
        with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) as client:
            db = client[MONGO_DB]
            collection = db[MONGO_COLLECTION]

            started_dt = session.userdata.started_at_dt or _utcnow()
            ended_dt = _utcnow()
            duration_seconds = int((ended_dt - started_dt).total_seconds())

            doc = {
                "session_id": str(uuid.uuid4()),
                "room": {"name": room_name},
                "agent_identity": os.getenv("AGENT_IDENTITY"),
                "sip": {
                    "attributes": session.userdata.sip_attrs or {},
                    "status": (session.userdata.sip_attrs or {}).get("sip.callStatus"),
                    "phoneNumber": (session.userdata.sip_attrs or {}).get("sip.phoneNumber"),
                    "callID": (session.userdata.sip_attrs or {}).get("sip.callID"),
                    "trunkID": (session.userdata.sip_attrs or {}).get("sip.trunkID"),
                    "trunkPhoneNumber": (session.userdata.sip_attrs or {}).get("sip.trunkPhoneNumber"),
                    "ruleID": (session.userdata.sip_attrs or {}).get("sip.ruleID"),
                },
                "whatsapp": {
                    "attempted": session.userdata.whatsapp_attempted,
                    "sent": session.userdata.whatsapp_sent,
                    "reason": session.userdata.whatsapp_reason,
                },
                "transcript": _build_transcript_from_history(session),
                "started_at": _utc_iso(started_dt),
                "ended_at": _utc_iso(ended_dt),
                "duration": {
                    "seconds": duration_seconds,
                    "hms": _hms(duration_seconds),
                },
            }

            res = collection.insert_one(doc)
            logger.info(f"[Mongo] Insert OK, _id={res.inserted_id}")
            return str(res.inserted_id)
    except Exception as e:
        logger.error(f"[Mongo] Failed to save session: {e}")
        return None

def process_batch_task(batch_id: str, phone_numbers: List[any], sip_trunk_id: str, max_concurrent: int = 5, delay: float = 0.5, user_name: str = None):
    """
    Task to be executed by APScheduler (or immediately).
    Handles both single and batch calls based on list length.
    """
    logger.info(f"[Task] Processing batch {batch_id} with {len(phone_numbers)} numbers")
    
    # DB Setup (safe)
    db = None
    batches_collection = None
    try:
        if mongo_client is not None:
            db = mongo_client[MONGO_DB]
            batches_collection = db["call_batches"]
            # Update status to running
            batches_collection.update_one(
                {"batch_id": batch_id}, 
                {"$set": {"status": "in_progress", "started_at": _utc_iso()}}
            )
    except Exception as e:
        logger.warning(f"[Task] DB update failed: {e}")

    # Execution
    try:
        # Import inside function to avoid circular deps if any, and ensure thread safety
        from route import make_multiple_outbound_calls, make_outbound_call
        import asyncio
        import concurrent.futures

        if len(phone_numbers) == 1:
            # Single Call
            phone = phone_numbers[0]
            try:
                loop = asyncio.get_running_loop()
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, make_outbound_call(phone, sip_trunk_id, user_name))
                    participant = future.result(timeout=30)
            except RuntimeError:
                participant = asyncio.run(make_outbound_call(phone, sip_trunk_id, user_name))
            
            if participant and batches_collection is not None:
                batches_collection.update_one(
                    {"batch_id": batch_id}, 
                    {"$set": {"status": "completed", "completed_at": _utc_iso(), "sip_call_id": participant.sip_call_id}}
                )
            elif batches_collection is not None:
                batches_collection.update_one({"batch_id": batch_id}, {"$set": {"status": "failed"}})
                
        else:
            # Batch Call
            try:
                loop = asyncio.get_running_loop()
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(
                        asyncio.run, 
                        make_multiple_outbound_calls(phone_numbers, sip_trunk_id, max_concurrent, delay, user_name)
                    )
                    results = future.result(timeout=300)
            except RuntimeError:
                results = asyncio.run(
                    make_multiple_outbound_calls(phone_numbers, sip_trunk_id, max_concurrent, delay, user_name)
                )

            if batches_collection is not None:
                successful = [r for r in results if r.get("success")]
                batches_collection.update_one(
                    {"batch_id": batch_id},
                    {"$set": {
                        "status": "completed", 
                        "completed_at": _utc_iso(),
                        "success_count": len(successful),
                        "fail_count": len(results) - len(successful)
                    }}
                )

    except Exception as e:
        logger.error(f"[Task] Execution failed: {e}")
        if batches_collection is not None:
            batches_collection.update_one({"batch_id": batch_id}, {"$set": {"status": "failed", "error": str(e)}})
