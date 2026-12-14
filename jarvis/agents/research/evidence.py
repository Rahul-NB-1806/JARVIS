"""Evidence and Claim Management for Research Agent."""

import re
from typing import List, Tuple
from jarvis.agents.research.models import (
    Source,
    Evidence,
    Claim,
    Finding,
)


class EvidenceManager:
    """Extracts, structures, and links claims to sources."""

    @staticmethod
    def extract_source_ids(text: str) -> List[int]:
        """Extract [Source X] references from text."""
        matches = re.findall(r"\[(?:Source\s*)?(\d+)\]", text, re.IGNORECASE)
        ids = []
        for m in matches:
            try:
                val = int(m)
                if val not in ids:
                    ids.append(val)
            except ValueError:
                pass
        return ids

    @staticmethod
    def create_findings_and_claims(
        raw_findings: List[str],
        round_num: int,
        sources: List[Source],
    ) -> Tuple[List[Finding], List[Claim]]:
        """Transform raw LLM finding strings into structured Finding and Claim objects."""
        findings: List[Finding] = []
        claims: List[Claim] = []

        for raw in raw_findings:
            if not raw or not raw.strip():
                continue
            text = raw.strip()
            src_ids = EvidenceManager.extract_source_ids(text)
            if not src_ids and sources:
                src_ids = [sources[0].id]

            finding = Finding(
                content=text,
                source_ids=src_ids,
                round_num=round_num,
                confidence=0.9,
            )
            findings.append(finding)

            # Convert finding to claim
            claim = Claim(
                claim_text=text,
                source_ids=src_ids,
                confidence=0.9 if len(src_ids) >= 1 else 0.7,
                is_verified=(len(src_ids) >= 2),
                supporting_evidence=[text],
            )
            claims.append(claim)

            # Link evidence back to sources
            for sid in src_ids:
                for s in sources:
                    if s.id == sid and text not in s.evidence_extracted:
                        s.evidence_extracted.append(text)

        return findings, claims
