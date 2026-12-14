"""Consolidation, Fact Supersession, and Summaries for Jarvis Memory."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Optional

from jarvis.memory.db import MemoryDB
from jarvis.memory.models import Fact, SummaryRecord

logger = logging.getLogger(__name__)


class MemoryConsolidator:
    """Manages session consolidation, fact supersession, and periodic compression."""

    def __init__(self, db: MemoryDB) -> None:
        self.db = db

    def consolidate_fact(
        self,
        statement: str,
        subject: str = "user",
        source_event: Optional[str] = None,
        confidence: float = 0.7,
    ) -> str:
        """Add a new fact and safely supersede any outdated fact in the matching category."""
        clean_statement = statement.strip()
        all_active = self.db.get_all_active_facts()

        # 1. Deduplication: Check if an identical active fact already exists
        for old in all_active:
            if (
                old.subject.lower() == subject.lower()
                and old.statement.strip().lower() == clean_statement.lower()
            ):
                logger.debug("Fact already active (%s): %s", old.fact_id, clean_statement)
                return old.fact_id

        # 2. Identify candidate facts to supersede based on category
        to_supersede: List[Fact] = []
        subj_lower = subject.lower()

        for old in all_active:
            old_subj_lower = old.subject.lower()
            old_stmt_lower = old.statement.lower()

            # Case A: User name
            if subj_lower == "user_name":
                if (
                    old_subj_lower == "user_name"
                    or old_stmt_lower.startswith("user name:")
                    or old_stmt_lower.startswith("name:")
                ):
                    to_supersede.append(old)

            # Case B: Preferred form of address
            elif subj_lower == "preferred_address":
                if (
                    old_subj_lower == "preferred_address"
                    or old_stmt_lower.startswith("preferred address:")
                    or old_stmt_lower.startswith("call me:")
                ):
                    to_supersede.append(old)

            # Case C: Interaction rule (exact trigger)
            elif subj_lower.startswith("interaction_rule:"):
                if old_subj_lower == subj_lower:
                    to_supersede.append(old)

            # Case D: Relationship / Creator claim
            elif subj_lower in ("relationship", "creator_claim"):
                if (
                    old_subj_lower in ("relationship", "creator_claim")
                    or old_stmt_lower.startswith("relationship:")
                ):
                    to_supersede.append(old)

            # Case E: Specific user preference (e.g., user_preference:hiking)
            elif subj_lower.startswith("user_preference:"):
                if old_subj_lower == subj_lower:
                    to_supersede.append(old)

            # Case F: General user preference
            elif subj_lower == "user_preference":
                old_prefix = old.statement.split(":", 1)[0].strip().lower()
                new_prefix = clean_statement.split(":", 1)[0].strip().lower()
                if old_subj_lower == "user_preference" and old_prefix == new_prefix:
                    to_supersede.append(old)

            # Case G: Generic subject match (e.g. project:jarvis)
            elif old_subj_lower == subj_lower:
                if subj_lower != "user":
                    to_supersede.append(old)
                else:
                    old_prefix = old.statement.split(":", 1)[0].strip().lower()
                    new_prefix = clean_statement.split(":", 1)[0].strip().lower()
                    if old_prefix == new_prefix:
                        to_supersede.append(old)

        new_fact = Fact(
            subject=subject,
            statement=clean_statement,
            confidence=confidence,
            source_event=source_event,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )

        new_id = self.db.insert_or_update_fact(new_fact)

        for old in to_supersede:
            if old.fact_id != new_id:
                logger.info(
                    "Superseding old fact %s ('%s') with %s ('%s')",
                    old.fact_id,
                    old.statement,
                    new_id,
                    clean_statement,
                )
                self.db.supersede_fact(old.fact_id, new_id)

        return new_id

    def create_session_summary(self, session_id: str) -> Optional[str]:
        """Generate a summary of the session turns and store it."""
        events = self.db.get_recent_events(session_id=session_id, limit=50)
        if not events:
            return None

        # Build natural summary
        user_topics = [e.content for e in events if e.role == "user"]
        assistant_points = [e.content for e in events if e.role == "assistant"]

        if not user_topics:
            return None

        summary_text = f"Session {session_id}: Discussed {len(user_topics)} user queries. Topics included: " + "; ".join(
            t[:60] for t in user_topics[:5]
        )

        covers_from = events[0].ts if events else datetime.now().isoformat()
        covers_to = events[-1].ts if events else datetime.now().isoformat()

        summary_rec = SummaryRecord(
            scope="session",
            covers_from=covers_from,
            covers_to=covers_to,
            text=summary_text,
        )

        summary_id = self.db.insert_summary(summary_rec)
        self.db.end_session(session_id, summary_id=summary_id)
        return summary_id
