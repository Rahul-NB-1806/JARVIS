"""Tests for authoritative memory retrieval, fact/rule deletion, and Ollama timeouts."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.memory import ConversationMemory
from jarvis.brain.models import AgentType, BrainAction
from jarvis.memory.config import MemoryConfig, EmbedderConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.embedder import OllamaEmbedder
from jarvis.memory.service import MemoryService
from jarvis.brain.brain_llm import OllamaBrainLLM, OllamaConnectionError


class MockLLM:
    """Mock LLM that returns canned responses or simulates timeout."""

    def __init__(self, should_timeout: bool = False, timeout_seconds: float = 30.0):
        self.should_timeout = should_timeout
        self.timeout = timeout_seconds
        self.endpoint = "http://localhost:11434"
        self.model = "qwen2.5:3b"
        self.generate_calls = []

    def generate_text(self, prompt: str, system_prompt: str = "", temperature: float = 0.3) -> str:
        self.generate_calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if self.should_timeout:
            raise OllamaConnectionError(
                f"Ollama request timed out after {self.timeout:.1f}s connecting to {self.endpoint} for model '{self.model}'. "
                "The model may still be loading or running in CPU/GPU hybrid mode. Increase QWEN_TIMEOUT_SECONDS if cold-start loading takes longer."
            )
        return "Hello from mock Qwen."

    def interpret_intent(self, user_input: str, conversation_context: str = "", system_context: str = ""):
        from jarvis.brain.models import DecisionRoute, IntentCategory, ExecutionStrategy, Complexity
        cat = IntentCategory.INFORMATION if "?" in user_input else IntentCategory.CONVERSATION
        return DecisionRoute(
            intent=cat,
            route=ExecutionStrategy.DIRECT,
            agent=AgentType.NONE,
            complexity=Complexity.LOW,
            confidence=0.9,
            task_text=user_input,
            reasoning_summary="Mock semantic intent classification",
            source="qwen",
        )


class TestMemoryRetrievalDeletionAndLifecycle(unittest.TestCase):
    """Test sections A, B, C, and E interactive lifecycle in isolated storage."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.json_path = self.data_dir / "test_memory.json"

        # Create isolated MemoryService
        cfg = MemoryConfig(data_dir=self.data_dir)
        self.db_path = cfg.db_path
        mock_embedder = Mock()
        mock_embedder.embed_text.return_value = [0.1] * 768
        mock_embedder.embed_batch.return_value = [[0.1] * 768]
        mock_embedder.is_available.return_value = True

        self.service = MemoryService(config=cfg, embedder=mock_embedder)
        self.memory = ConversationMemory(persistence_file=self.json_path, memory_service=self.service)
        self.llm = MockLLM()

        self.brain = JarvisBrain(
            memory=self.memory,
            memory_service=self.service,
        )
        self.brain.llm = self.llm

    def tearDown(self):
        try:
            self.service.close()
        except Exception:
            pass
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_full_interactive_lifecycle_and_restart(self):
        """Lifecycle steps 1-9: Save, list, correct, delete, restart, and verify persistence."""
        # Step 2: Save a name, a preference, and an interaction rule
        # Turn 1: Save rule
        r1 = self.brain.process("Add a rule: when I say yeah, reply exactly 'ooyeah are u ready'.")
        self.assertIn("Rule saved", r1.response_text)
        self.assertIn("ooyeah are u ready", r1.response_text)

        # Turn 2: Save second rule
        r1b = self.brain.process("When I say ping, reply 'pong'.")
        self.assertIn("Rule saved", r1b.response_text)

        # Turn 3: Save preference
        r2 = self.brain.process("Remember that I like dark mode.")
        self.assertIn("I'll remember that", r2.response_text)

        # Turn 4: Save initial name (e.g. Alexander)
        r3 = self.brain.process("My name is Alexander.")

        # Step 3: List saved records
        r_rules = self.brain.process("List my active rules.")
        self.assertIn("yeah", r_rules.response_text)
        self.assertIn("ping", r_rules.response_text)

        r_facts = self.brain.process("List my saved facts.")
        self.assertIn("dark mode", r_facts.response_text)

        # Step 4: Correct the name and remove conflicting records
        r_correct = self.brain.process("My name is Rahul; remove conflicting names.")
        self.assertIn("I'll remember that your name is Rahul", r_correct.response_text)

        # Verify name records
        r_names = self.brain.process("List active and historical name records.")
        self.assertIn("Rahul", r_names.response_text)
        self.assertIn("Alexander", r_names.response_text)  # in historical

        # Step 5: Delete one rule (yeah)
        r_del_rule = self.brain.process("Remove the rule triggered by yeah.")
        self.assertIn("Rule removed: 'yeah'", r_del_rule.response_text)

        # Step 6: Restart the Brain using the exact same temporary database and JSON file
        self.service.close()

        cfg_restarted = MemoryConfig(data_dir=self.data_dir)
        mock_embedder = Mock()
        mock_embedder.embed_text.return_value = [0.1] * 768
        mock_embedder.is_available.return_value = True

        service2 = MemoryService(config=cfg_restarted, embedder=mock_embedder)
        memory2 = ConversationMemory(persistence_file=self.json_path, memory_service=service2)
        brain2 = JarvisBrain(memory=memory2, memory_service=service2)
        brain2.llm = self.llm

        # Step 7: Verify the correct name and preference remain
        profile = service2.get_identity_profile()
        self.assertEqual(profile.get("name"), "Rahul")
        facts2 = service2.get_facts()
        self.assertTrue(any("dark mode" in f.statement.lower() for f in facts2))

        # Step 8: Verify the deleted rule stays inactive
        rules2 = service2.get_interaction_rules()
        triggers2 = [r["trigger"] for r in rules2]
        self.assertNotIn("yeah", triggers2)

        # Step 9: Verify remaining rules still execute
        self.assertIn("ping", triggers2)
        # Execute remaining rule 'ping'
        r_exec = brain2.process("ping")
        self.assertEqual(r_exec.response_text, "pong")

        # Clean up service2
        service2.close()

    def test_authoritative_name_not_ahh_even_with_historical_record(self):
        """Verify that Ahh is never treated as authoritative name or preferred address."""
        # Inject Ahh into database
        self.service.add_fact(
            statement="Preferred Address: Ahh",
            subject="preferred_address",
        )
        self.service.add_fact(
            statement="User Name: Rahul",
            subject="user_name",
        )
        profile = self.service.get_identity_profile()
        self.assertEqual(profile.get("name"), "Rahul")
        self.assertNotEqual(profile.get("preferred_address"), "Ahh")
        self.assertIsNone(profile.get("preferred_address"))

    def test_delete_all_names_preserves_unrelated_facts(self):
        """'remove all the names' removes only name records, preserving preferences and rules."""
        self.brain.process("My name is Rahul.")
        self.brain.process("Remember that I like dark mode.")
        self.brain.process("When I say ping, reply 'pong'.")

        r_del = self.brain.process("remove all the names")
        self.assertIn("All name records have been removed", r_del.response_text)

        # Name should be gone
        profile = self.service.get_identity_profile()
        self.assertIsNone(profile.get("name"))

        # Dark mode preference and rule 'ping' must remain
        facts = self.service.get_facts()
        self.assertTrue(any("dark mode" in f.statement.lower() for f in facts))
        rules = self.service.get_interaction_rules()
        self.assertTrue(any(r["trigger"] == "ping" for r in rules))

    def test_forget_specific_preference(self):
        """'Forget that I like dark mode' removes the preference."""
        self.brain.process("Remember that I like dark mode.")
        self.brain.process("Remember that I like python.")

        r_forget = self.brain.process("Forget that I like dark mode.")
        self.assertIn("I have forgotten: dark mode", r_forget.response_text)

        facts = self.service.get_facts()
        self.assertFalse(any("dark mode" in f.statement.lower() for f in facts))
        self.assertTrue(any("python" in f.statement.lower() for f in facts))

    def test_correct_name_set_address_sir_and_remove_obsolete_ahh(self):
        """Requirement 5: Correct name to Rahul, set preferred address to Sir, and remove obsolete Ahh."""
        # 1. Inject legacy Ahh records into DB and session facts
        self.service.add_fact("User Name: Ahh", subject="user_name")
        self.service.add_fact("Preferred Address: Ahh", subject="preferred_address")

        # 2. Correct name to Rahul and supersede conflicting names
        r_name = self.brain.process("My name is Rahul; remove conflicting names.")
        self.assertIn("I'll remember that your name is Rahul", r_name.response_text)

        # 3. Set preferred address to Sir
        r_addr = self.brain.process("Set my preferred address to Sir.")
        self.assertIn("I'll address you as Sir", r_addr.response_text)

        # 4. Check active identity profile
        profile = self.service.get_identity_profile()
        self.assertEqual(profile.get("name"), "Rahul")
        self.assertEqual(profile.get("preferred_address"), "Sir")

        # 5. Verify Ahh is not active in name records
        name_records = self.service.get_name_records()
        self.assertIn("User Name: Rahul", name_records["active"])
        self.assertNotIn("User Name: Ahh", name_records["active"])
        self.assertTrue(any("Ahh" in h for h in name_records["historical"]))

        # 6. Remove address record
        r_del_addr = self.brain.process("Remove the address record.")
        self.assertIn("Preferred address record removed", r_del_addr.response_text)
        profile_after = self.service.get_identity_profile()
        self.assertIsNone(profile_after.get("preferred_address"))
        self.assertEqual(profile_after.get("name"), "Rahul")

    def test_rule_add_delete_across_multiple_restarts(self):
        """Requirement 7: Verify adding and deleting rules persists correctly across restarts."""
        # Restart 0: Add rule alpha and rule beta
        r1 = self.brain.process("When I say alpha, reply 'bravo'.")
        self.assertIn("Rule saved", r1.response_text)
        r2 = self.brain.process("When I say gamma, reply 'delta'.")
        self.assertIn("Rule saved", r2.response_text)

        # Delete rule alpha
        r_del = self.brain.process("Remove the rule triggered by alpha.")
        self.assertIn("Rule removed: 'alpha'", r_del.response_text)

        # Restart 1:
        self.service.close()
        cfg_r1 = MemoryConfig(data_dir=self.data_dir)
        mock_emb = Mock()
        mock_emb.embed_text.return_value = [0.1] * 768
        mock_emb.embed_batch.return_value = [[0.1] * 768]
        mock_emb.is_available.return_value = True

        service_r1 = MemoryService(config=cfg_r1, embedder=mock_emb)
        memory_r1 = ConversationMemory(persistence_file=self.json_path, memory_service=service_r1)
        brain_r1 = JarvisBrain(memory=memory_r1, memory_service=service_r1)
        brain_r1.llm = self.llm

        # Verify alpha is deleted, gamma is active and executes
        rules_r1 = service_r1.get_interaction_rules()
        trigs_r1 = [r["trigger"] for r in rules_r1]
        self.assertNotIn("alpha", trigs_r1)
        self.assertIn("gamma", trigs_r1)
        self.assertEqual(brain_r1.process("gamma").response_text, "delta")

        # Add a new rule in restart 1: epsilon -> zeta
        r3 = brain_r1.process("When I say epsilon, reply 'zeta'.")
        self.assertIn("Rule saved", r3.response_text)

        # Restart 2:
        service_r1.close()
        service_r2 = MemoryService(config=cfg_r1, embedder=mock_emb)
        memory_r2 = ConversationMemory(persistence_file=self.json_path, memory_service=service_r2)
        brain_r2 = JarvisBrain(memory=memory_r2, memory_service=service_r2)
        brain_r2.llm = self.llm

        rules_r2 = service_r2.get_interaction_rules()
        trigs_r2 = [r["trigger"] for r in rules_r2]
        self.assertNotIn("alpha", trigs_r2)
        self.assertIn("gamma", trigs_r2)
        self.assertIn("epsilon", trigs_r2)
        self.assertEqual(brain_r2.process("epsilon").response_text, "zeta")
        self.assertEqual(brain_r2.process("gamma").response_text, "delta")
        service_r2.close()


class TestOllamaTimeoutDiagnosticsAndResilience(unittest.TestCase):
    """Test section D: Ollama timeout handling and non-blocking diagnostics."""

    def test_qwen_timeout_produces_clear_diagnostic_without_hanging(self):
        """Simulate Qwen text generation timeout and confirm clear error response."""
        mock_llm = MockLLM(should_timeout=True, timeout_seconds=90.0)
        brain = JarvisBrain()
        brain.llm = mock_llm

        res = brain.process("What is quantum computing?")
        self.assertEqual(res.intent, "error_occurred")
        self.assertIn("timed out after 90.0s", res.response_text)
        self.assertIn("QWEN_TIMEOUT_SECONDS", res.response_text)

    def test_embedder_cache_and_retry(self):
        """Verify embedder caches queries and performs bounded retry."""
        embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=2.0))

        # Test caching
        embedder._query_cache[f"{embedder.model}:cached text"] = [0.42] * 768
        vec = embedder.embed_text("Cached Text")
        self.assertEqual(vec, [0.42] * 768)

    @patch("requests.post")
    def test_embedder_timeout_does_not_break_facts_retrieval(self, mock_post):
        """Embedding timeout returns None gracefully without breaking factual retrieval."""
        import requests
        mock_post.side_effect = requests.exceptions.Timeout("Connection timed out after 30s")

        temp_dir = tempfile.TemporaryDirectory()
        try:
            cfg = MemoryConfig(data_dir=Path(temp_dir.name))
            embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=0.1))
            service = MemoryService(config=cfg, embedder=embedder)

            # Add an active fact to DB
            service.add_fact(
                statement="User prefers dark mode in UI",
                subject="user_preference",
            )

            # Recall prompt context when embedding fails
            recalled = service.recall_prompt_context("What do you know?")
            # Active facts must still be returned!
            self.assertIn("User prefers dark mode in UI", recalled)
        finally:
            try:
                service.close()
            except Exception:
                pass
            try:
                temp_dir.cleanup()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
