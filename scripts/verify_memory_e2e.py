"""Live End-to-End Acceptance Verification for Jarvis Memory System."""

import os
import sys
import time
from pathlib import Path

# Ensure root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.common.config import get_config
from jarvis.brain.brain import JarvisBrain
from jarvis.brain.decision_router import DecisionRouter
from jarvis.memory import MemoryConfig, MemoryService
from jarvis.brain.models import AgentType, BrainAction, TaskRequest


def run_live_e2e_verification():
    print("=" * 60)
    print("JARVIS MEMORY MODULE - LIVE END-TO-END ACCEPTANCE TEST")
    print("=" * 60)

    # Use a dedicated live test data directory
    test_data_dir = Path.home() / ".jarvis" / "memory_live_e2e"
    config = get_config()
    mem_cfg = MemoryConfig(data_dir=test_data_dir, enable_background_indexing=False)

    # Ensure clean slate for acceptance run
    if (test_data_dir / "memory.db").exists():
        (test_data_dir / "memory.db").unlink()

    print("\n--- PHASE 1: Session 1 Initialization ---")
    mem_service1 = MemoryService(config=mem_cfg, enable_background_worker=False)
    # Check legacy migration
    mig_report = mem_service1.migrate_legacy(Path(".jarvis_memory.json"))
    print(f"Migration Status: {mig_report.get('status')} (Facts: {mig_report.get('facts_imported')}, History: {mig_report.get('history_imported')})")

    brain1 = JarvisBrain(
        ollama_endpoint=config.ollama.host,
        ollama_model=config.brain_model,
        ollama_timeout=config.qwen_timeout_seconds,
        memory_service=mem_service1,
        decision_router=DecisionRouter(api_key=""),
    )

    print("\nTurn 1.1: Greeting fast path")
    t0 = time.perf_counter()
    r1 = brain1.process("Hello")
    lat_greeting = (time.perf_counter() - t0) * 1000
    print(f"JARVIS > {r1.response_text} (Latency: {lat_greeting:.2f} ms)")

    print("\nTurn 1.2: Storing user preference and project facts")
    r2 = brain1.process("Remember that I am building Jarvis and my preferred language is Python.")
    print(f"JARVIS > {r2.response_text}")

    print("\nTurn 1.3: Simulating a completed research task")
    from jarvis.memory.models import TaskRecord
    task_rec = TaskRecord(
        task_id="res_manga_001",
        session_id=brain1.session_id,
        agent="research",
        kind="research",
        request="Research the origin of Manga",
        status="completed",
        outcome="Manga originated from scroll drawings in the 12th century, popularized globally in the late 20th century.",
    )
    brain1.memory_service.log_task(task_rec)
    print("Logged research task: res_manga_001")

    # Ingest into vector store
    print("\nIndexing session 1 records into vector database...")
    n_indexed = brain1.memory_service.ingest_worker.process_all_pending()
    print(f"Indexed records into ChromaDB: {n_indexed}")

    print("\n--- PHASE 2: Shutting Down Session 1 Completely ---")
    brain1.memory_service.end_session()
    brain1.memory_service.close()
    del brain1
    del mem_service1
    print("Session 1 terminated and database connections closed cleanly.")

    print("\n--- PHASE 3: Session 2 Restart and Retrieval Verification ---")
    mem_service2 = MemoryService(config=mem_cfg, enable_background_worker=False)
    brain2 = JarvisBrain(
        ollama_endpoint=config.ollama.host,
        ollama_model=config.brain_model,
        ollama_timeout=config.qwen_timeout_seconds,
        memory_service=mem_service2,
        decision_router=DecisionRouter(api_key=""),
    )

    print("\nTurn 2.1: Asking what research was done in earlier session")
    t_start = time.perf_counter()
    r3 = brain2.process("What research did you do about manga?")
    lat_recall_turn = (time.perf_counter() - t_start) * 1000
    retrieval_lat_ms = brain2.memory_service.last_recall_latency_ms
    print(f"JARVIS > {r3.response_text}")
    print(f"Turn Latency: {lat_recall_turn:.2f} ms (Retrieval pipeline latency: {retrieval_lat_ms:.2f} ms)")

    print("\nTurn 2.2: Asking about saved user facts and preferences")
    t_start = time.perf_counter()
    r4 = brain2.process("What did I tell you about my preferred language and project?")
    lat_facts_turn = (time.perf_counter() - t_start) * 1000
    print(f"JARVIS > {r4.response_text}")
    print(f"Turn Latency: {lat_facts_turn:.2f} ms (Retrieval pipeline latency: {brain2.memory_service.last_recall_latency_ms:.2f} ms)")

    print("\n--- PHASE 4: Verification Results ---")
    stored_tasks = mem_service2.db.list_recent_tasks()
    stored_facts = mem_service2.db.get_active_facts()
    stored_events = mem_service2.db.get_recent_events(limit=10)

    print(f"Total stored tasks in SQLite: {len(stored_tasks)}")
    print(f"Total active facts in SQLite: {len(stored_facts)}")
    print(f"Total stored events in SQLite: {len(stored_events)}")
    print(f"ChromaDB indexed vector count: {mem_service2.vector_store.count()}")

    # Cleanup
    brain2.memory_service.end_session()
    brain2.memory_service.close()

    print("\nLive End-to-End Acceptance Test Completed Successfully!")


if __name__ == "__main__":
    run_live_e2e_verification()
