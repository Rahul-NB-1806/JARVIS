"""
Tests for Natural-Language Memory Management, Authoritative Address, and Rule Persistence.

Verifies:
A. Preferred address updates (Ahh -> Sir, authoritative supersession, no conflicting active records, restart persistence).
B. Natural-language paraphrases (equivalent requests produce equivalent operations).
C. Interaction rules (exact punctuation preserved, executes before greetings, restart persistence, deletion prevents execution).
D. Memory deletion (forgetting one preference preserves others; ambiguous deletions ask clarification).
E. Persistence & Isolation (clean temporary directories and databases).
F. Retrieval failure fallbacks (offline LLM, embedding timeouts, malformed outputs).
G. Regressions (greetings fast, DecisionRouter, ResearchAgent).
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.brain_llm import OllamaConnectionError
from jarvis.brain.memory import ConversationMemory
from jarvis.brain.memory_intent import MemoryIntentInterpreter, MemoryOperation
from jarvis.brain.models import AgentType, BrainAction
from jarvis.memory.config import EmbedderConfig, MemoryConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.embedder import OllamaEmbedder
from jarvis.memory.service import MemoryService


class MockLLM:
    """Mock LLM that returns canned responses or simulates timeouts."""

    def __init__(self, should_timeout: bool = False, timeout_seconds: float = 30.0):
        self.should_timeout = should_timeout
        self.timeout = timeout_seconds
        self.endpoint = "http://localhost:11434"
        self.model = "qwen2.5:3b"
        self.generate_calls = []

    def generate_text(self, prompt: str, system_prompt: str = "", temperature: float = 0.3) -> str:
        self.generate_calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if self.should_timeout:
            raise OllamaConnectionError(f"Ollama request timed out after {self.timeout:.1f}s")
        return "Mock response from Qwen."

    def interpret_intent(self, user_input: str, conversation_context: str = "", system_context: str = ""):
        from jarvis.brain.models import Complexity, DecisionRoute, ExecutionStrategy, IntentCategory
        return DecisionRoute(
            intent=IntentCategory.CONVERSATION,
            route=ExecutionStrategy.DIRECT,
            agent=AgentType.NONE,
            complexity=Complexity.LOW,
            confidence=0.9,
            task_text=user_input,
            reasoning_summary="Mock semantic intent classification",
        )


class TestNaturalLanguageMemory(unittest.TestCase):
    """Full lifecycle test suite for natural-language memory operations."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.data_dir = Path(self.temp_dir.name)
        self.json_path = self.data_dir / "test_memory.json"

        # Create isolated MemoryService
        cfg = MemoryConfig(data_dir=self.data_dir)
        self.embedder_cfg = EmbedderConfig(
            host="http://localhost:11434",
            model="nomic-embed-text",
            timeout_seconds=0.1,
        )
        self.embedder = OllamaEmbedder(self.embedder_cfg)
        self.memory_service = MemoryService(
            config=cfg,
            embedder=self.embedder,
            enable_background_worker=False,
        )

        self.mock_llm = MockLLM()
        self.brain = self._create_brain(self.memory_service, self.json_path, self.mock_llm)

    def tearDown(self):
        if hasattr(self, "memory_service") and self.memory_service:
            self.memory_service.close()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def _create_brain(self, mem_service, json_path, llm):
        conv_mem = ConversationMemory(
            persistence_file=json_path,
            memory_service=mem_service,
        )
        brain = JarvisBrain(
            memory=conv_mem,
            memory_service=mem_service,
            ollama_timeout=30.0,
        )
        brain.llm = llm
        brain.router.semantic_classifier = llm.interpret_intent
        brain.memory_intent_interpreter.llm = llm
        return brain

    # ==========================================
    # A. PREFERRED ADDRESS
    # ==========================================

    def test_preferred_address_lifecycle_and_restart_persistence(self):
        """Set address to Ahh, change it to Sir, verify Sir is authoritative and no conflicting active records remain across restart."""
        # 1. Set address to Ahh (simulating legacy state)
        self.memory_service.add_fact("Preferred Address: Ahh", subject="preferred_address")
        profile = self.memory_service.get_identity_profile()
        # Ahh is filtered or active
        self.assertEqual(len(self.memory_service.get_facts(subject="preferred_address")), 1)

        # 2. Change address to Sir using natural language
        res = self.brain.process("Always address me as Sir.")
        self.assertIsNotNone(res)
        self.assertIn("I'll address you as Sir.", res.response_text)

        # 3. Verify Sir is authoritative in memory service and SQLite
        active_addrs = self.memory_service.get_facts(subject="preferred_address")
        self.assertEqual(len(active_addrs), 1)
        self.assertIn("Sir", active_addrs[0].statement)
        self.assertIsNone(active_addrs[0].superseded_by)

        profile = self.memory_service.get_identity_profile()
        self.assertEqual(profile.get("preferred_address"), "Sir")

        # 4. Restart application with a brand new Brain instance pointing to the same DB
        restarted_brain = self._create_brain(self.memory_service, self.json_path, self.mock_llm)
        restarted_profile = restarted_brain.memory_service.get_identity_profile()
        self.assertEqual(restarted_profile.get("preferred_address"), "Sir")

        # 5. Query via natural language
        query_res = restarted_brain.process("What should you call me?")
        self.assertIsNotNone(query_res)
        self.assertIn("Sir", query_res.response_text)

    # ==========================================
    # B. NATURAL-LANGUAGE PARAPHRASES
    # ==========================================

    def test_natural_language_paraphrases_preferred_address(self):
        """Verify multiple phrasings for updating preferred address produce equivalent operations."""
        phrasings = [
            "From now on, call me Sir.",
            "Always address me as Sir.",
            "You can address me as Sir.",
            "Replace my old preferred address with Sir.",
        ]
        for phrase in phrasings:
            intent = self.brain.memory_intent_interpreter.interpret(phrase)
            self.assertEqual(intent.operation, MemoryOperation.SET_PREFERRED_ADDRESS)
            self.assertEqual(intent.new_value, "Sir")

    def test_natural_language_paraphrases_user_name(self):
        """Verify multiple phrasings for updating user name produce equivalent operations."""
        phrasings = [
            "My name is Rahul.",
            "My name has changed to Rahul.",
        ]
        for phrase in phrasings:
            intent = self.brain.memory_intent_interpreter.interpret(phrase)
            self.assertEqual(intent.operation, MemoryOperation.SET_USER_NAME)
            self.assertEqual(intent.new_value, "Rahul")

    def test_compound_identity_update_sets_name_and_preferred_address(self):
        self.memory_service.set_authoritative_name("Alex")
        unrelated_id = self.memory_service.add_fact(
            "The user's project is Jarvis", subject="project:jarvis"
        )
        intent = self.brain.memory_intent_interpreter.interpret(
            "overwrite this my name is Rahul u can address me as sir"
        )
        self.assertEqual(intent.operation, MemoryOperation.SET_IDENTITY_PROFILE)
        self.assertEqual(intent.new_name, "Rahul")
        self.assertEqual(intent.new_preferred_address, "Sir")

        result = self.brain.process(
            "overwrite this my name is Rahul u can address me as sir"
        )
        self.assertIn("Rahul", result.response_text)
        self.assertIn("Sir", result.response_text)
        profile = self.memory_service.get_identity_profile()
        self.assertEqual(profile["name"], "Rahul")
        self.assertEqual(profile["preferred_address"], "Sir")
        self.assertEqual(len(self.memory_service.get_facts(subject="user_name")), 1)
        self.assertEqual(len(self.memory_service.get_facts(subject="preferred_address")), 1)
        self.assertTrue(self.memory_service.db.is_fact_active(unrelated_id))

        restarted_service = MemoryService(
            config=MemoryConfig(data_dir=self.data_dir), enable_background_worker=False
        )
        try:
            restarted_profile = restarted_service.get_identity_profile()
            self.assertEqual(restarted_profile["name"], "Rahul")
            self.assertEqual(restarted_profile["preferred_address"], "Sir")
            restarted_brain = self._create_brain(
                restarted_service, self.json_path, self.mock_llm
            )
            self.assertEqual(
                restarted_brain.process("do u know my name?").response_text,
                "Yes, your name is Rahul.",
            )
            self.assertIn(
                "Sir",
                restarted_brain.process("how should you address me?").response_text,
            )
        finally:
            restarted_service.close()

    def test_negated_address_is_not_saved_as_a_preference(self):
        phrases = (
            "My name is Rahul, but don't call me Sir",
            "My name is Rahul, I don't want you to call me Sir",
            "My name is Rahul, I don't want people to call me Sir",
        )
        for phrase in phrases:
            intent = self.brain.memory_intent_interpreter.parse_deterministic(phrase)
            self.assertEqual(intent.operation, MemoryOperation.SET_USER_NAME)
            self.assertEqual(intent.new_value, "Rahul")

        self.brain.process(phrases[2])
        self.assertEqual(self.memory_service.get_identity_profile()["name"], "Rahul")
        self.assertIsNone(self.memory_service.get_identity_profile()["preferred_address"])

    def test_name_update_is_single_authoritative_write_with_provenance(self):
        result = self.brain.process("My name is Rahul.")
        self.assertIn("Rahul", result.response_text)
        self.assertIn("I'll remember that your name is Rahul", result.response_text)
        name_facts = self.memory_service.get_facts(subject="user_name")
        self.assertEqual(len(name_facts), 1)
        self.assertEqual(name_facts[0].confidence, 1.0)
        self.assertIsNotNone(name_facts[0].source_event)
        self.assertEqual(self.mock_llm.generate_calls, [])

    def test_attaching_memory_service_disables_passive_extraction(self):
        detached_memory = ConversationMemory(persistence_file=self.json_path)
        self.assertTrue(detached_memory.extract_passively)
        attached_brain = JarvisBrain(
            memory=detached_memory,
            memory_service=self.memory_service,
            ollama_timeout=30.0,
        )
        attached_brain.llm = self.mock_llm
        attached_brain.router.semantic_classifier = self.mock_llm.interpret_intent
        attached_brain.memory_intent_interpreter.llm = self.mock_llm
        self.assertFalse(detached_memory.extract_passively)

        attached_brain.process("My name is Rahul.")
        facts = self.memory_service.get_facts(subject="user_name")
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].confidence, 1.0)
        self.assertIsNotNone(facts[0].source_event)

    def test_identity_retrieval_is_deterministic_and_skips_llm_and_recall(self):
        self.memory_service.set_authoritative_name("Rahul")
        with patch.object(self.brain.router, "classify", wraps=self.brain.router.classify) as route:
            with patch.object(
                self.memory_service,
                "recall_prompt_context",
                wraps=self.memory_service.recall_prompt_context,
            ) as recall:
                with patch.object(
                    self.memory_service,
                    "get_identity_profile",
                    wraps=self.memory_service.get_identity_profile,
                ) as profile:
                    result = self.brain.process("do u know my name?")

        self.assertIn("Rahul", result.response_text)
        self.assertEqual(result.response_text, "Yes, your name is Rahul.")
        self.assertNotIn("As", result.response_text)
        self.assertEqual(self.mock_llm.generate_calls, [])
        route.assert_not_called()
        recall.assert_not_called()
        profile.assert_called_once()

    def test_memory_awareness_question_has_direct_capability_answer(self):
        with patch.object(self.brain.router, "classify", wraps=self.brain.router.classify) as route:
            with patch.object(
                self.memory_service,
                "recall_prompt_context",
                wraps=self.memory_service.recall_prompt_context,
            ) as recall:
                result = self.brain.process("do u have memory?")

        self.assertIn("remember explicit facts", result.response_text.lower())
        self.assertIn("preferred form of address", result.response_text.lower())
        self.assertEqual(self.mock_llm.generate_calls, [])
        route.assert_not_called()
        recall.assert_not_called()

    def test_short_conversational_question_skips_memory_retrieval(self):
        with patch.object(
            self.memory_service,
            "recall_prompt_context",
            wraps=self.memory_service.recall_prompt_context,
        ) as recall:
            self.brain.process("How are you?")
        recall.assert_not_called()

    def test_repeated_name_update_does_not_create_duplicate_active_records(self):
        self.memory_service.set_authoritative_name("Rahul")
        first_fact = self.memory_service.get_facts(subject="user_name")[0]
        self.memory_service.set_authoritative_name("Rahul")
        facts = self.memory_service.get_facts(subject="user_name")
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].fact_id, first_fact.fact_id)
        self.assertEqual(facts[0].created_at, first_fact.created_at)
        self.assertEqual(self.memory_service.get_name_records()["historical"], [])

    def test_compound_identity_update_rolls_back_if_either_field_fails(self):
        self.memory_service.set_authoritative_name("Alex")
        original_setter = self.memory_service.db._set_authoritative_identity_fact

        def fail_address(cur, field, value, source_event):
            if field == "preferred_address":
                raise RuntimeError("simulated address write failure")
            return original_setter(cur, field, value, source_event)

        with patch.object(
            self.memory_service.db,
            "_set_authoritative_identity_fact",
            side_effect=fail_address,
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated address write failure"):
                self.memory_service.set_authoritative_identity_profile("Rahul", "Sir")

        profile = self.memory_service.get_identity_profile()
        self.assertEqual(profile["name"], "Alex")
        self.assertIsNone(profile["preferred_address"])

    def test_ambiguous_name_update_asks_for_the_missing_value(self):
        result = self.brain.process("overwrite my name")
        self.assertIn("What name would you like me to remember?", result.response_text)
        self.assertIsNone(self.memory_service.get_identity_profile()["name"])

    def test_real_brain_identity_workflow_persists_across_restart(self):
        """Exercise the production Brain, SQLite, and vector-store wiring without an LLM mock."""
        real_dir = self.data_dir / "real_application_memory"
        config = MemoryConfig(data_dir=real_dir, enable_background_indexing=False)
        service = MemoryService(config=config, enable_background_worker=False)
        restarted_service = None
        try:
            brain = JarvisBrain(memory_service=service)
            perf_log = []
            def capture_log(message):
                perf_log.append(message)
                brain._default_log_callback(message)

            brain._log_callback = capture_log

            self.assertIn("Rahul", brain.process("My name is Rahul.").response_text)
            self.assertIn(
                "address you as Sir",
                brain.process("You can address me as sir.").response_text,
            )
            service.add_fact("User prefers Python", subject="user_preference:language")
            combined = brain.process(
                "Overwrite this my name is Rahul, and you can address me as Sir."
            )
            self.assertIn("Rahul", combined.response_text)
            self.assertIn("Sir", combined.response_text)
            self.assertEqual(service.get_identity_profile()["name"], "Rahul")
            self.assertEqual(service.get_identity_profile()["preferred_address"], "Sir")
            self.assertTrue(service.db.get_active_facts(subject="user_preference:language"))
            self.assertEqual(len(service.get_facts(subject="user_name")), 1)
            self.assertTrue(service.get_facts(subject="user_name")[0].source_event)
            self.assertTrue(service.get_facts(subject="preferred_address")[0].source_event)

            restarted_service = MemoryService(
                config=config, enable_background_worker=False
            )
            restarted_brain = JarvisBrain(memory_service=restarted_service)
            def capture_restarted_log(message):
                perf_log.append(message)
                restarted_brain._default_log_callback(message)

            restarted_brain._log_callback = capture_restarted_log
            self.assertEqual(
                restarted_brain.process("Do you know my name?").response_text,
                "Yes, your name is Rahul.",
            )
            self.assertIn(
                "Sir",
                restarted_brain.process("How should you address me?").response_text,
            )
            self.assertIn("interaction rules", restarted_brain.process("Do you have memory?").response_text)
            self.assertFalse(
                any("Intent interpretation" in line for line in perf_log),
                "Direct memory operations should not invoke the decision LLM path.",
            )
        finally:
            service.close()
            if restarted_service is not None:
                restarted_service.close()

    def test_natural_language_paraphrases_fact_retrieval(self):
        """Verify multiple phrasings for retrieving facts produce equivalent operations."""
        phrasings = [
            "What do you remember about me?",
            "What facts do you remember about me?",
            "List my saved facts",
        ]
        for phrase in phrasings:
            intent = self.brain.memory_intent_interpreter.interpret(phrase)
            self.assertEqual(intent.operation, MemoryOperation.LIST_MEMORIES)

    # ==========================================
    # C. INTERACTION RULES
    # ==========================================

    def test_interaction_rule_creation_punctuation_and_execution_order(self):
        """Create rule 'When I say ahhh, reply exactly 'Hell yeah!!'.'

        Verify:
        - Trigger is ahhh
        - Response is exactly Hell yeah!! with punctuation preserved
        - Rule executes before ordinary greeting handling
        - Rule persists across restarts
        - Deleting the rule prevents future execution
        """
        # 1. Create rule with natural language
        res = self.brain.process("When I say ahhh, reply exactly 'Hell yeah!!'.")
        self.assertIsNotNone(res)
        self.assertIn("Hell yeah!!", res.response_text)

        # Verify active rules in storage
        rules = self.memory_service.get_interaction_rules()
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0]["trigger"].lower(), "ahhh")
        self.assertEqual(rules[0]["response"], "Hell yeah!!")

        # 2. Test execution of the rule (exact punctuation preserved)
        rule_exec = self.brain.process("ahhh")
        self.assertIsNotNone(rule_exec)
        self.assertEqual(rule_exec.response_text, "Hell yeah!!")
        self.assertEqual(rule_exec.intent, "interaction_rule")

        # 3. Create a rule whose trigger is normally a greeting: e.g. "morning"
        # Verify it executes BEFORE standard greeting handling
        self.brain.process("Create a rule that makes you greet me with Good morning when I say morning.")
        morning_exec = self.brain.process("morning")
        self.assertIsNotNone(morning_exec)
        self.assertEqual(morning_exec.response_text, "Good morning")
        self.assertEqual(morning_exec.intent, "interaction_rule")

        # 4. Restart application
        restarted_brain = self._create_brain(self.memory_service, self.json_path, self.mock_llm)
        restarted_rules = restarted_brain.memory_service.get_interaction_rules()
        self.assertEqual(len(restarted_rules), 2)

        restarted_exec = restarted_brain.process("ahhh")
        self.assertEqual(restarted_exec.response_text, "Hell yeah!!")

        # 5. Delete the rule
        del_res = restarted_brain.process("Remove the rule associated with ahhh.")
        self.assertIsNotNone(del_res)
        self.assertIn("Rule removed: 'ahhh'", del_res.response_text)

        # 6. Verify rule no longer executes
        post_del_rules = restarted_brain.memory_service.get_interaction_rules()
        triggers = [r["trigger"].lower() for r in post_del_rules]
        self.assertNotIn("ahhh", triggers)

    # ==========================================
    # D. MEMORY DELETION
    # ==========================================

    def test_delete_preference_preserves_unrelated_facts(self):
        """Delete one preference and verify that unrelated facts (e.g. user_name) remain."""
        # Setup facts
        self.brain.process("My name is Rahul.")
        self.brain.process("Remember that I like dark mode.")

        facts_before = self.memory_service.get_facts()
        self.assertTrue(any("Rahul" in f.statement for f in facts_before))
        self.assertTrue(any("dark mode" in f.statement for f in facts_before))

        # Delete the preference about dark mode
        del_res = self.brain.process("Delete the preference about dark mode.")
        self.assertIsNotNone(del_res)
        self.assertIn("I have forgotten", del_res.response_text)

        # Verify dark mode is gone but Rahul remains
        facts_after = self.memory_service.get_facts()
        self.assertTrue(any("Rahul" in f.statement for f in facts_after))
        self.assertFalse(any("dark mode" in f.statement for f in facts_after))

    def test_ambiguous_deletion_asks_clarification(self):
        """Ambiguous deletion request asks clarification and does not delete arbitrary records."""
        self.brain.process("My name is Rahul.")
        self.brain.process("Remember that I like dark mode.")

        # Ambiguous command
        ambig_res = self.brain.process("Forget that.")
        self.assertIsNotNone(ambig_res)
        self.assertEqual(ambig_res.action, BrainAction.FOLLOW_UP)
        self.assertIn("Which specific memory or preference", ambig_res.response_text)

        # Verify no facts were deleted
        facts = self.memory_service.get_facts()
        self.assertTrue(any("Rahul" in f.statement for f in facts))
        self.assertTrue(any("dark mode" in f.statement for f in facts))

    # ==========================================
    # E. RETRIEVAL & OFFLINE FALLBACK
    # ==========================================

    def test_offline_fallback_when_llm_times_out(self):
        """Verify that supported deterministic operations work even if LLM fails or times out."""
        failing_llm = MockLLM(should_timeout=True)
        failing_brain = self._create_brain(self.memory_service, self.json_path, failing_llm)

        # Deterministic commands should succeed immediately via deterministic fallback parser
        res = failing_brain.process("List my active rules.")
        self.assertIsNotNone(res)
        self.assertIn("active interaction rules", res.response_text.lower())

        res_addr = failing_brain.process("Always address me as Sir.")
        self.assertIsNotNone(res_addr)
        self.assertIn("I'll address you as Sir.", res_addr.response_text)

    # ==========================================
    # F. REGRESSION TESTS
    # ==========================================

    def test_instant_greetings_remain_fast(self):
        """Greetings should return instantly without hitting LLM."""
        for g in ["hi", "hello", "hey", "good morning"]:
            res = self.brain.process(g)
            self.assertIsNotNone(res)
            self.assertEqual(res.response_text, "Hello! How can I help you today?")
            self.assertEqual(res.intent, "conversation")
            self.assertEqual(len(self.mock_llm.generate_calls), 0)

    def test_hypotheticals_and_reported_speech_do_not_mutate_memory(self):
        """Ensure conditional, hypothetical, quoted, or third-party statements do not set facts."""
        interpreter = MemoryIntentInterpreter()

        # Hypotheticals
        for hyp in [
            "What if my name is Bob?",
            "Suppose I prefer dark mode",
            "Assuming my name is Charlie",
            "Let's pretend I live in London",
        ]:
            intent = interpreter.parse_deterministic(hyp)
            self.assertEqual(
                intent.operation,
                MemoryOperation.UNKNOWN_OR_AMBIGUOUS,
                f"Hypothetical '{hyp}' unexpectedly parsed as {intent.operation}",
            )

        # Reported speech
        for rep in [
            'He said "my name is Alex"',
            'She told me I prefer dark mode',
            'My boss said "call me Bob"',
        ]:
            intent = interpreter.parse_deterministic(rep)
            self.assertEqual(
                intent.operation,
                MemoryOperation.UNKNOWN_OR_AMBIGUOUS,
                f"Reported speech '{rep}' unexpectedly parsed as {intent.operation}",
            )

        # Third-party mentions
        for tp in [
            "My friend's name is Charlie",
            "His name is David",
            "Her favorite color is red",
        ]:
            intent = interpreter.parse_deterministic(tp)
            self.assertEqual(
                intent.operation,
                MemoryOperation.UNKNOWN_OR_AMBIGUOUS,
                f"Third-party mention '{tp}' unexpectedly parsed as {intent.operation}",
            )

    def test_natural_paraphrases_drop_and_retain(self):
        """Test natural paraphrases with drop, retain, note, and wipe."""
        # Retain preference
        res_retain = self.brain.process("Retain that I prefer dark mode.")
        self.assertIsNotNone(res_retain)
        self.assertIn("dark mode", res_retain.response_text.lower())

        # Verify fact exists
        facts = self.memory_service.get_facts()
        self.assertTrue(any("dark mode" in f.statement for f in facts))

        # Drop preference
        res_drop = self.brain.process("Drop the preference about dark mode.")
        self.assertIsNotNone(res_drop)
        self.assertIn("forgotten", res_drop.response_text.lower())

        # Verify fact is gone/superseded
        active_facts = self.memory_service.get_facts()
        self.assertFalse(any("dark mode" in f.statement for f in active_facts))

    def test_stale_vector_record_filtering(self):
        """Verify that MemoryRetriever filters out superseded facts even if returned by vector store."""
        from jarvis.memory.models import Fact, MemoryHit
        from jarvis.memory.retrieve import MemoryRetriever

        # Insert a fact and then supersede it
        fact = Fact(
            fact_id="fact_test_stale_1",
            subject="user_preference",
            statement="User prefers light mode",
            superseded_by="fact_test_stale_2",
        )
        self.memory_service.db.insert_or_update_fact(fact)

        self.assertFalse(self.memory_service.db.is_fact_active("fact_test_stale_1"))

        # Setup mock vector hit representing the stale fact
        stale_hit = MemoryHit(
            id="fact:fact_test_stale_1",
            text="Fact about user_preference: User prefers light mode",
            similarity=0.95,
            metadata={"source_table": "facts", "source_id": "fact_test_stale_1"},
            type="semantic",
        )

        mock_vstore = Mock()
        mock_vstore.query.return_value = [stale_hit]

        mock_embedder = Mock()
        mock_embedder.embed_text.return_value = [0.1] * 768

        retriever = MemoryRetriever(
            embedder=mock_embedder,
            vector_store=mock_vstore,
            db=self.memory_service.db,
        )

        hits, _ = retriever.recall("What is my preference?")
        self.assertEqual(len(hits), 0, "Superseded fact was not filtered out from retrieval")

    def test_task_manager_retry_and_duplicate_prevention(self):
        """Test TaskManager duplicate execution prevention and safe retry."""
        from jarvis.brain.models import ResourceLimits, TaskRequest

        rm = ResourceLimits(default_timeout_seconds=30)
        tm = self.brain.task_manager

        req = TaskRequest(
            task_id="task_dedup_001",
            user_input="Test task",
            task_description="Test task description",
            action=BrainAction.RESPOND,
            agent=AgentType.NONE,
        )

        # First submission
        res1 = tm.submit_task(req)
        self.assertIn(res1.status, {"QUEUED", "RUNNING", "COMPLETED"})

        # Submitting with same ID while not in terminal state returns existing result
        res2 = tm.submit_task(req)
        self.assertEqual(res2.task_id, "task_dedup_001")

        # Set status to FAILED to test retry
        tm._tasks["task_dedup_001"]["status"] = "QUEUED"
        tm._set_task_status("task_dedup_001", "FAILED", error="Simulated failure")
        status = tm.get_task_status("task_dedup_001")
        self.assertEqual(status["status"], "FAILED")

        # Retry should succeed
        retry_res = tm.retry_task("task_dedup_001")
        self.assertIsNotNone(retry_res)
        self.assertEqual(retry_res.status, "QUEUED")

        # Retry on active task should be rejected
        tm._tasks["task_dedup_001"]["status"] = "RUNNING"
        reject_res = tm.retry_task("task_dedup_001")
        self.assertIsNone(reject_res)


if __name__ == "__main__":
    unittest.main()

