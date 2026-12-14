"""Tests for natural-language interaction rule creation, ambiguity handling, and persistence."""

import os
import shutil
import tempfile
from pathlib import Path
import pytest

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.models import AgentType, BrainAction, ResponseMode
from jarvis.brain.memory import ConversationMemory
from jarvis.brain.memory_intent import MemoryIntentInterpreter, MemoryIntent, MemoryOperation
from jarvis.memory.config import MemoryConfig
from jarvis.memory.service import MemoryService


def _process_text(brain: JarvisBrain, text: str) -> str:
    """Helper to process text through Brain and return the response text."""
    dec = brain.process(text)
    return dec.response_text or ""


class TestNaturalLanguageInteractionRules:
    """Covers all requirements for natural language interaction rule creation."""

    @pytest.mark.parametrize(
        "query,expected_trigger,expected_response",
        [
            # 1. User original failing query with 'u'
            ("can u add a rule like if i say ti then u should start with hell yeah", "ti", "hell yeah"),
            # 2. Query with 'you'
            ("can you add a rule like if i say ti then you should start with hell yeah", "ti", "hell yeah"),
            # 3. Introductory phrase with colon
            ("please add a rule: when I say ping, reply with pong", "ping", "pong"),
            # 4. Inverted pattern with 'starts with'
            ("create a rule that starts with Welcome aboard when I say join", "join", "Welcome aboard"),
            # 5. Quoted response preserving punctuation
            ('if I say launch, then u should start with "All systems go!"', "launch", "All systems go!"),
            # 6. Additional flexible variations
            ("add a rule like if I say bravo then u should reply with Well done", "bravo", "Well done"),
            ("create a rule that begins with Hello friend when I say hey", "hey", "Hello friend"),
            ("Whenever I type status, respond with all green", "status", "all green"),
            ("If I say activate then start with System online", "activate", "System online"),
            ("reply with goodbye whenever I type exit", "exit", "goodbye"),
            ("greet me with Welcome back if I say return", "return", "Welcome back"),
        ],
    )
    def test_deterministic_rule_extraction_accuracy(self, query, expected_trigger, expected_response):
        """Verify deterministic parsing extracts trigger and response with high precision and no leaks."""
        interpreter = MemoryIntentInterpreter()
        intent = interpreter.parse_deterministic(query)

        assert intent.operation == MemoryOperation.CREATE_RULE
        assert intent.target_key == expected_trigger
        assert intent.new_value == expected_response
        assert not intent.needs_clarification
        # Verify instruction prefixes did not leak into response
        for leak in ["start with", "reply with", "respond with", "then you should", "then u should"]:
            assert not intent.new_value.lower().startswith(leak)

    def test_quoted_response_preservation(self):
        """Preserve exact punctuation, capitalization, and inner quotes."""
        interpreter = MemoryIntentInterpreter()
        intent = interpreter.parse_deterministic('if I say launch, then u should start with "All systems go!"')
        assert intent.operation == MemoryOperation.CREATE_RULE
        assert intent.target_key == "launch"
        assert intent.new_value == "All systems go!"
        assert intent.new_value.endswith("!")

    def test_incomplete_or_ambiguous_rules_trigger_clarification(self):
        """If user asks to add or create a rule, but trigger or response is missing, clarify instead of failing."""
        interpreter = MemoryIntentInterpreter()
        expected_clarification = (
            "Could not identify rule trigger and response. Please clarify the trigger phrase and the desired response."
        )

        ambiguous_queries = [
            "create a rule",
            "add a rule",
            "can you add a rule?",
            "can u please add a rule",
            "please add a new interaction rule",
            "can u add a rule like if i say ti",  # missing response
            "add a rule like reply with pong",   # missing trigger
        ]

        for q in ambiguous_queries:
            intent = interpreter.parse_deterministic(q)
            assert intent.operation == MemoryOperation.CREATE_RULE, f"Failed for {q}"
            assert intent.needs_clarification, f"Expected needs_clarification=True for {q}"
            assert intent.clarification_prompt == expected_clarification, f"Unexpected prompt for {q}"

    def test_non_rules_not_falsely_matched(self):
        """Regular conversational conditionals or questions must not falsely match as interaction rules."""
        interpreter = MemoryIntentInterpreter()
        non_rules = [
            "If I say so myself, that was awesome",
            "When I say I am happy, I really mean it",
            "Whenever I type quickly I make mistakes",
            "What is the weather like today?",
            "Can you write a python script for sorting lists?",
        ]

        for nr in non_rules:
            intent = interpreter.parse_deterministic(nr)
            assert intent.operation != MemoryOperation.CREATE_RULE, f"Falsely matched {nr} as rule"

    def test_end_to_end_rule_creation_and_execution_in_brain(self, tmp_path):
        """End-to-end test with JarvisBrain:
        1. User creates rule 'can u add a rule like if i say ti then u should start with hell yeah'
        2. Brain confirms rule creation.
        3. User sends 'ti' -> Brain immediately outputs 'hell yeah'.
        4. Brain instance restarted with the same persistent DB -> 'ti' still outputs 'hell yeah'.
        """
        cfg = MemoryConfig(data_dir=tmp_path, enable_background_indexing=False)
        mem_service = MemoryService(config=cfg, enable_background_worker=False)
        brain = JarvisBrain(memory_service=mem_service)

        # 1. Create rule
        create_resp = _process_text(
            brain, "can u add a rule like if i say ti then u should start with hell yeah"
        )
        assert "Rule saved" in create_resp
        assert "ti" in create_resp
        assert "hell yeah" in create_resp

        # 2. Trigger rule in same session
        trigger_resp = _process_text(brain, "ti")
        assert trigger_resp == "hell yeah"

        # Case-insensitive trigger match
        trigger_resp_upper = _process_text(brain, "TI")
        assert trigger_resp_upper == "hell yeah"

        # Substring / sentence must not falsely trigger exact rule
        other_resp = _process_text(brain, "ti is a chemical element symbol")
        assert other_resp != "hell yeah"

        # 3. Simulate process restart: fresh MemoryService and JarvisBrain on same data_dir
        mem_service_restarted = MemoryService(config=cfg, enable_background_worker=False)
        brain_restarted = JarvisBrain(memory_service=mem_service_restarted)

        # Verify rule works immediately after restart
        trigger_after_restart = _process_text(brain_restarted, "ti")
        assert trigger_after_restart == "hell yeah"

    def test_brain_clarification_on_vague_rule_request(self, tmp_path):
        """Verify brain responds with the specific clarification prompt for ambiguous rule requests."""
        cfg = MemoryConfig(data_dir=tmp_path, enable_background_indexing=False)
        mem_service = MemoryService(config=cfg, enable_background_worker=False)
        brain = JarvisBrain(memory_service=mem_service)

        resp = _process_text(brain, "can u add a rule like if i say ti")
        assert "Could not identify rule trigger and response. Please clarify the trigger phrase and the desired response." in resp

    def test_standalone_brain_rule_support(self, tmp_path):
        """Verify rule creation and trigger works even when Brain runs without MemoryService (standalone memory)."""
        persist_file = tmp_path / "standalone_mem.json"
        mem = ConversationMemory(persistence_file=persist_file)
        brain = JarvisBrain(memory=mem)

        create_resp = _process_text(
            brain, "can u add a rule like if i say ti then u should start with hell yeah"
        )
        assert "Rule saved" in create_resp or "hell yeah" in create_resp

        resp = _process_text(brain, "ti")
        assert resp == "hell yeah"
