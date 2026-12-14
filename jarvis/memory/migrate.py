"""Migration Utility from .jarvis_memory.json to SQLite Authoritative Memory."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from jarvis.memory.db import MemoryDB
from jarvis.memory.models import Fact

logger = logging.getLogger(__name__)


class MemoryMigrator:
    """Migrates legacy JSON memory stores to SQLite safely and idempotently."""

    def __init__(self, db: MemoryDB, source_file: Optional[Path | str] = None) -> None:
        self.db = db
        self.source_file = Path(source_file) if source_file else Path(".jarvis_memory.json")

    def backup_source(self) -> Optional[Path]:
        """Create a backup of the source file."""
        if not self.source_file.is_file():
            return None
        backup_path = self.source_file.with_suffix(".json.bak")
        shutil.copy2(self.source_file, backup_path)
        logger.info("Backed up %s to %s", self.source_file, backup_path)
        return backup_path

    def migrate(self) -> Dict[str, Any]:
        """Execute idempotent migration of legacy memory data into SQLite."""
        report = {
            "status": "SKIPPED",
            "source_file": str(self.source_file),
            "backup_file": None,
            "facts_imported": 0,
            "history_imported": 0,
            "already_migrated": False,
        }

        if not self.source_file.is_file():
            report["status"] = "SOURCE_NOT_FOUND"
            return report

        # Check if already migrated
        migrated_flag = self.db.get_meta("legacy_migration_completed")
        if migrated_flag == "true":
            report["status"] = "ALREADY_MIGRATED"
            report["already_migrated"] = True
            return report

        # Create backup
        backup_path = self.backup_source()
        report["backup_file"] = str(backup_path) if backup_path else None

        try:
            with open(self.source_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                report["status"] = "INVALID_JSON_SCHEMA"
                return report

            # 1. Migrate Active Facts
            facts = data.get("facts", {})
            history = data.get("history", {})
            updated_at = data.get("updated_at", datetime.now().isoformat())

            facts_imported = 0
            history_imported = 0

            # First, import history entries as superseded facts if present
            if isinstance(history, dict):
                for key, old_values in history.items():
                    if isinstance(old_values, list):
                        for val in old_values:
                            fact_id = f"legacy_hist_{key}_{abs(hash(str(val)))}"
                            # Check if exists
                            if not self.db.get_fact(fact_id):
                                self.db.insert_or_update_fact(
                                    Fact(
                                        fact_id=fact_id,
                                        subject=key,
                                        statement=f"{key}: {val}",
                                        confidence=0.7,
                                        created_at=updated_at,
                                        updated_at=updated_at,
                                        superseded_by="legacy_active",
                                    )
                                )
                                history_imported += 1

            # Second, import current active facts
            if isinstance(facts, dict):
                for key, val in facts.items():
                    fact_id = f"legacy_fact_{key}"
                    if not self.db.get_fact(fact_id):
                        self.db.insert_or_update_fact(
                            Fact(
                                fact_id=fact_id,
                                subject=key,
                                statement=f"{key.replace('_', ' ').title()}: {val}",
                                confidence=0.8,
                                created_at=updated_at,
                                updated_at=updated_at,
                                superseded_by=None,
                            )
                        )
                        facts_imported += 1

            self.db.set_meta("legacy_migration_completed", "true")
            self.db.set_meta("legacy_migration_at", datetime.now().isoformat())

            report["status"] = "SUCCESS"
            report["facts_imported"] = facts_imported
            report["history_imported"] = history_imported
            logger.info("Legacy memory migration completed: %s", report)
            return report

        except Exception as e:
            logger.error("Legacy memory migration failed: %s", e, exc_info=True)
            report["status"] = f"FAILED: {e}"
            return report
