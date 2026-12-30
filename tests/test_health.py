import unittest
from unittest.mock import MagicMock, patch
from starlette.testclient import TestClient

from app.main import app


class TestHealthEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, raise_server_exceptions=False)

    @patch("app.main.mcp_client")
    @patch("app.main.settings")
    def test_health_healthy(self, mock_settings, mock_mcp_client):
        """When MCP client is connected and LLM token is present, /health returns 200."""
        mock_settings.hf_token = "valid_hf_token_123"
        mock_settings.gcp_project_id = ""
        mock_mcp_client.is_connected = True

        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["checks"]["llm_token"], "ok")
        self.assertEqual(data["checks"]["mcp_sse_transport"], "connected")
        self.assertEqual(data["checks"]["secrets_provider"], "environment")

        # Verify security headers are returned
        self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(response.headers.get("Referrer-Policy"), "no-referrer")

    @patch("app.main.mcp_client")
    @patch("app.main.settings")
    def test_health_degraded_when_mcp_disconnected(self, mock_settings, mock_mcp_client):
        """When MCP client is disconnected, /health returns 503 degraded."""
        mock_settings.hf_token = "valid_hf_token_123"
        mock_settings.gcp_project_id = "test-gcp-proj"
        mock_mcp_client.is_connected = False

        response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)

        data = response.json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["checks"]["mcp_sse_transport"], "disconnected")
        self.assertEqual(data["checks"]["secrets_provider"], "gcp_secret_manager")

    @patch("app.main.mcp_client")
    @patch("app.main.settings")
    def test_health_degraded_when_llm_token_missing(self, mock_settings, mock_mcp_client):
        """When LLM token is missing, /health returns 503 degraded."""
        mock_settings.hf_token = ""
        mock_settings.gcp_project_id = ""
        mock_mcp_client.is_connected = True

        response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)

        data = response.json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["checks"]["llm_token"], "missing_or_invalid")


if __name__ == "__main__":
    unittest.main()
