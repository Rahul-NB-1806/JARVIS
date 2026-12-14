"""Dry-run and optional review/repair script for Jarvis SQLite Facts table.

SAFE AND NON-DESTRUCTIVE BY DEFAULT:
- Connects in read-only mode by default (--dry-run).
- Displays all currently active facts, superseded facts, and contradictions.
- Only performs changes if --apply is explicitly passed and confirmed.
- Automatically creates a timestamped .bak backup file before any modifications.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path


def inspect_and_review(db_path: Path, apply: bool = False, assume_yes: bool = False) -> None:
    if not db_path.is_file():
        print(f"Error: Database file not found at {db_path}")
        return

    print("=" * 70)
    print("JARVIS FACT STORE REVIEW & AUDIT TOOL")
    print(f"Target Database: {db_path}")
    print(f"Mode: {'APPLY FIXES' if apply else 'DRY RUN (READ-ONLY)'}")
    print("=" * 70)

    # Read-only inspection
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn_ro = sqlite3.connect(uri, uri=True)
    conn_ro.row_factory = sqlite3.Row
    cur_ro = conn_ro.cursor()

    cur_ro.execute("SELECT * FROM facts ORDER BY created_at ASC")
    all_facts = cur_ro.fetchall()
    conn_ro.close()

    print(f"\nTotal Facts in Database: {len(all_facts)}")
    active_facts = [f for f in all_facts if not f["superseded_by"]]
    superseded_facts = [f for f in all_facts if f["superseded_by"]]

    print(f"Active Facts: {len(active_facts)}")
    print(f"Superseded Facts: {len(superseded_facts)}\n")

    print("--- ACTIVE FACTS ---")
    for f in active_facts:
        print(f"[{f['fact_id']}] Subject: {f['subject']} | Statement: '{f['statement']}' (Created: {f['created_at']})")

    # Analyze name records
    name_facts = [
        f for f in active_facts
        if f["subject"] == "user_name"
        or f["statement"].lower().startswith("user name:")
        or f["statement"].lower().startswith("name:")
    ]

    addr_facts = [
        f for f in active_facts
        if f["subject"] == "preferred_address"
        or f["statement"].lower().startswith("preferred address:")
    ]

    print("\n--- AUDIT FINDINGS ---")
    if len(name_facts) > 1:
        print(f"[!] Contradiction Found: {len(name_facts)} active name records detected:")
        for nf in name_facts:
            print(f"    - [{nf['fact_id']}] {nf['statement']} (created {nf['created_at']})")
    else:
        print(f"[OK] Name records consistent ({len(name_facts)} active).")

    if addr_facts:
        print(f"[OK] Preferred form of address records ({len(addr_facts)} active):")
        for af in addr_facts:
            print(f"    - [{af['fact_id']}] {af['statement']}")
    else:
        print("[INFO] No explicit preferred address record found.")

    if not apply:
        print("\n[DRY RUN COMPLETE] No changes were made to the database.")
        print("To review and resolve active name duplicates by keeping only the latest explicit name:")
        print("Run with: python scripts/repair_facts_dryrun.py --apply")
        return

    # If --apply requested, enforce safety confirmation
    if not assume_yes:
        print("\n" + "!" * 70)
        print("SAFETY CONFIRMATION REQUIRED")
        print(f"Target: {db_path}")
        print("!" * 70)
        try:
            confirm = input("Type 'CONFIRM' to proceed with safety backup and repair, or press Enter to cancel: ")
        except (EOFError, KeyboardInterrupt):
            confirm = ""
        if confirm.strip() != "CONFIRM":
            print("[ABORTED] User did not confirm. Zero changes made to the database.")
            return

    # 1. Create backup
    backup_file = db_path.with_name(f"{db_path.name}.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(db_path, backup_file)
    print(f"[OK] Created safety backup: {backup_file}")

    conn_rw = sqlite3.connect(str(db_path))
    cur_rw = conn_rw.cursor()
    now_str = datetime.now().isoformat()

    # If multiple name facts exist, keep the newest one and supersede older ones
    if len(name_facts) > 1:
        newest = name_facts[-1]
        older = name_facts[:-1]
        print(f"\nPreserving newest name: [{newest['fact_id']}] '{newest['statement']}'")
        for old in older:
            print(f"Superseding older name [{old['fact_id']}] '{old['statement']}' -> superseded_by={newest['fact_id']}")
            cur_rw.execute(
                "UPDATE facts SET superseded_by = ?, updated_at = ? WHERE fact_id = ?",
                (newest["fact_id"], now_str, old["fact_id"]),
            )

    conn_rw.commit()
    conn_rw.close()
    print("\n[OK] Repair completed successfully and committed.")


def main():
    default_db = Path.home() / ".jarvis" / "memory" / "memory.db"
    parser = argparse.ArgumentParser(description="Review and repair Jarvis facts database.")
    parser.add_argument(
        "--db",
        type=Path,
        default=default_db,
        help=f"Path to SQLite database (default: {default_db})",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply supersession repair to conflicting active records after safety backup",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Bypass interactive confirmation prompt when applying",
    )
    args = parser.parse_args()
    inspect_and_review(args.db, apply=args.apply, assume_yes=args.yes)


if __name__ == "__main__":
    main()
