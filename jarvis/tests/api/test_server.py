"""Unit tests for JarvisApiServer and FastAPI endpoints."""

import unittest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from jarvis.api.server import JarvisApiServer, create_app
from jarvis.brain.models import (
    BrainDecision,
    BrainAction,
    IntentCategory,
    AgentType,
    Complexity,
    TaskResult,
)


class TestJarvisApiServer(unittest.TestCase):

    def setUp(self):
        self.env_patcher = patch.dict("os.environ", {"JARVIS_ALLOW_UNAUTHENTICATED_LOCAL": "1"})
        self.env_patcher.start()

        self.mock_brain = MagicMock()
        self.mock_brain.ollama_model = "qwen2.5:3b"
        self.mock_brain.ollama_endpoint = "http://localhost:11434"

        # Mock memory
        self.mock_brain.memory.get_facts.return_value = {"user_name": "TestUser"}
        self.mock_brain.memory._fact_history = {}
        self.mock_brain.memory.get_messages.return_value = []
        self.mock_brain.memory.get_task_records.return_value = []

        # Mock task manager
        self.mock_brain.task_manager.list_tasks.return_value = [
            {
                "task_id": "task-test-1",
                "status": "COMPLETED",
                "agent_type": "research",
                "user_request": "research AI agents",
                "created_at": 1000.0,
                "completed_at": 1005.0,
                "duration_sec": 5.0,
                "error": None,
            }
        ]
        self.mock_brain.task_manager.get_task_status.return_value = {
            "task_id": "task-test-1",
            "status": "COMPLETED",
            "agent_type": "research",
            "user_request": "research AI agents",
            "created_at": 1000.0,
            "completed_at": 1005.0,
            "duration_sec": 5.0,
            "error": None,
        }
        self.mock_brain.task_manager.get_task_result.return_value = TaskResult(
            task_id="task-test-1",
            status="COMPLETED",
            agent=AgentType.RESEARCH,
            result="Research findings on AI agents.",
        )
        self.mock_brain.task_manager.cancel_task.return_value = True

        # Mock brain decision
        self.sample_decision = BrainDecision(
            action=BrainAction.RESPOND,
            intent=IntentCategory.CONVERSATION.value,
            requires_agent=False,
            agent=AgentType.NONE,
            task="Hello Jarvis",
            response_text="Hello from mock brain!",
            task_id=None,
            priority=1,
            reasoning_summary="Direct greeting response",
        )
        self.mock_brain.process.return_value = self.sample_decision

        self.server = JarvisApiServer(brain=self.mock_brain)
        self.client = TestClient(self.server.app)

    def test_handle_query_backward_compatibility(self):
        res = self.server.handle_query("hi")
        self.assertIsInstance(res, dict)
        self.assertEqual(res["response_text"], "Hello from mock brain!")
        self.assertEqual(res["action"], "RESPOND")

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["brain_model"], "qwen2.5:3b")
        self.assertIn("research", data["registered_agents"])

    def test_chat_endpoint_success(self):
        resp = self.client.post("/api/chat", json={"query": "Hello Jarvis"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["response_text"], "Hello from mock brain!")
        self.assertEqual(data["action"], "RESPOND")
        self.assertEqual(data["intent"], "CONVERSATION")
        self.assertIn("execution_time_sec", data)
        self.mock_brain.process.assert_called_with("Hello Jarvis")

    def test_chat_error_log_does_not_include_user_prompt(self):
        secret = "api_key=SensitiveValue123456"
        self.mock_brain.process.side_effect = RuntimeError("mock processing failure")

        with self.assertLogs("jarvis.api.server", level="ERROR") as captured:
            response = self.client.post("/api/chat", json={"query": secret})

        self.assertEqual(response.status_code, 500)
        self.assertNotIn("SensitiveValue123456", "\n".join(captured.output))

    def test_chat_endpoint_empty_query_rejected(self):
        resp = self.client.post("/api/chat", json={"query": "   "})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Query cannot be empty", resp.json()["detail"])

    def test_list_tasks_endpoint(self):
        resp = self.client.get("/api/tasks")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["task_id"], "task-test-1")
        self.assertEqual(data[0]["status"], "COMPLETED")

    def test_get_task_success(self):
        resp = self.client.get("/api/tasks/task-test-1")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["task_id"], "task-test-1")
        self.assertEqual(data["result"], "Research findings on AI agents.")

    def test_get_task_not_found(self):
        self.mock_brain.task_manager.get_task_status.return_value = None
        resp = self.client.get("/api/tasks/task-unknown")
        self.assertEqual(resp.status_code, 404)

    def test_cancel_task_success(self):
        resp = self.client.post("/api/tasks/task-test-1/cancel")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "CANCELLED")

    def test_cancel_task_failure(self):
        self.mock_brain.task_manager.cancel_task.return_value = False
        resp = self.client.post("/api/tasks/task-test-1/cancel")
        self.assertEqual(resp.status_code, 400)

    def test_get_memory_endpoint(self):
        resp = self.client.get("/api/memory")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["facts"]["user_name"], "TestUser")

    def test_store_fact_endpoint(self):
        resp = self.client.post("/api/memory/facts", json={"key": "favorite_food", "value": "Pizza"})
        self.assertEqual(resp.status_code, 200)
        self.mock_brain.memory.store_fact.assert_called_with("favorite_food", "Pizza")

    def test_reset_memory_endpoint(self):
        resp = self.client.post("/api/memory/reset?clear_persisted=true")
        self.assertEqual(resp.status_code, 200)
        self.mock_brain.memory.reset.assert_called_with(clear_persisted=True)

    def tearDown(self):
        self.env_patcher.stop()

    def test_default_unauthenticated_requests_rejected_across_sensitive_endpoints(self):
        """Without JARVIS_API_KEY and without JARVIS_ALLOW_UNAUTHENTICATED_LOCAL, all sensitive endpoints return 401."""
        with patch.dict("os.environ", {}, clear=True):
            endpoints = [
                ("POST", "/api/chat", {"query": "Hello"}),
                ("GET", "/api/tasks", None),
                ("GET", "/api/tasks/task-test-1", None),
                ("POST", "/api/tasks/task-test-1/cancel", None),
                ("POST", "/api/tasks/task-test-1/retry", None),
                ("GET", "/api/memory", None),
                ("POST", "/api/memory/facts", {"key": "test_k", "value": "test_v"}),
                ("POST", "/api/memory/reset", None),
            ]
            for method, endpoint, payload in endpoints:
                if method == "POST":
                    resp = self.client.post(endpoint, json=payload if payload else None)
                else:
                    resp = self.client.get(endpoint)
                self.assertEqual(
                    resp.status_code, 401,
                    f"Endpoint {endpoint} was not protected by default: got {resp.status_code}",
                )

            # Health endpoint remains accessible
            health_resp = self.client.get("/api/health")
            self.assertEqual(health_resp.status_code, 200)

    def test_remote_unauthenticated_request_forbidden_even_with_local_optin(self):
        """Remote requests without an API key must be rejected with 403 even if local opt-in is enabled."""
        with patch("jarvis.api.server._is_local_request", return_value=False):
            resp = self.client.post("/api/chat", json={"query": "Hello"})
            self.assertEqual(resp.status_code, 403)
            self.assertIn("Remote API access requires JARVIS_API_KEY", resp.json()["detail"])

    def test_api_key_authentication_enforced(self):
        with patch.dict("os.environ", {"JARVIS_API_KEY": "supersecretkey"}, clear=True):
            # Unauthorized request without key
            resp_no_key = self.client.post("/api/chat", json={"query": "Hello"})
            self.assertEqual(resp_no_key.status_code, 401)

            # Unauthorized request with invalid key
            resp_bad_key = self.client.post(
                "/api/chat", json={"query": "Hello"}, headers={"X-API-Key": "wrongkey"}
            )
            self.assertEqual(resp_bad_key.status_code, 401)

            # Authorized request with X-API-Key header
            resp_good_key = self.client.post(
                "/api/chat", json={"query": "Hello"}, headers={"X-API-Key": "supersecretkey"}
            )
            self.assertEqual(resp_good_key.status_code, 200)

            # Authorized request with Authorization: Bearer token
            resp_bearer = self.client.post(
                "/api/chat", json={"query": "Hello"}, headers={"Authorization": "Bearer supersecretkey"}
            )
            self.assertEqual(resp_bearer.status_code, 200)

            # Sensitive endpoints: memory reset and fact store with valid key
            resp_reset = self.client.post(
                "/api/memory/reset", headers={"X-API-Key": "supersecretkey"}
            )
            self.assertEqual(resp_reset.status_code, 200)

            resp_fact = self.client.post(
                "/api/memory/facts",
                json={"key": "test_auth", "value": "secret_fact"},
                headers={"Authorization": "Bearer supersecretkey"},
            )
            self.assertEqual(resp_fact.status_code, 200)

    def test_chat_query_oversized_rejected(self):
        huge_query = "x" * 8193
        resp = self.client.post("/api/chat", json={"query": huge_query})
        self.assertEqual(resp.status_code, 422)  # Pydantic validation error

    def test_store_fact_invalid_key_rejected(self):
        resp = self.client.post("/api/memory/facts", json={"key": "invalid key with spaces!", "value": "test"})
        self.assertEqual(resp.status_code, 422)

    def test_retry_task_success(self):
        self.mock_brain.task_manager.retry_task.return_value = TaskResult(
            task_id="task-test-1",
            status="QUEUED",
            agent=AgentType.RESEARCH,
        )
        resp = self.client.post("/api/tasks/task-test-1/retry")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "QUEUED")

    def test_retry_task_rejected_when_not_in_failed_state(self):
        self.mock_brain.task_manager.retry_task.return_value = None
        resp = self.client.post("/api/tasks/task-test-1/retry")
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()

