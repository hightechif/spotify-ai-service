import os
import unittest
from unittest.mock import MagicMock, patch

from app.secrets import SecretResolver


class TestSecretResolver(unittest.TestCase):
    def setUp(self):
        self.original_env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.original_env)

    def test_fallback_to_environment_when_no_gcp_project(self):
        """When GCP_PROJECT_ID is empty, resolver should read directly from os.environ."""
        os.environ["TEST_SECRET_KEY"] = "local_env_secret_123"
        resolver = SecretResolver(project_id="")

        val = resolver.resolve("TEST_SECRET_KEY")
        self.assertEqual(val, "local_env_secret_123")

        status = resolver.get_provider_status()
        self.assertEqual(status["provider"], "environment")
        self.assertFalse(status["secret_manager_connected"])

    def test_fallback_default_value_when_missing(self):
        """When key is missing from env and GCP is not configured, returns default value."""
        resolver = SecretResolver(project_id="")
        val = resolver.resolve("NON_EXISTENT_KEY", default="default_val")
        self.assertEqual(val, "default_val")

    def test_gcp_secret_manager_success(self):
        """When GCP_PROJECT_ID is present and API succeeds, returns Secret Manager value."""
        os.environ["TEST_GCP_SECRET"] = "stale_local_value"
        resolver = SecretResolver(project_id="my-gcp-project")

        # Mock SecretManagerServiceClient
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.payload.data = b"gcp_super_secret_payload\n"
        mock_client.access_secret_version.return_value = mock_response

        resolver._client = mock_client
        resolver._client_initialized = True

        val = resolver.resolve("TEST_GCP_SECRET")
        self.assertEqual(val, "gcp_super_secret_payload")
        mock_client.access_secret_version.assert_called_once_with(
            request={"name": "projects/my-gcp-project/secrets/TEST_GCP_SECRET/versions/latest"}
        )

        status = resolver.get_provider_status()
        self.assertEqual(status["provider"], "gcp_secret_manager")
        self.assertTrue(status["secret_manager_connected"])

    def test_gcp_secret_manager_exception_falls_back_to_env(self):
        """When GCP Secret Manager throws an exception, resolver gracefully falls back to os.environ."""
        os.environ["TEST_FALLBACK_KEY"] = "env_fallback_value"
        resolver = SecretResolver(project_id="my-gcp-project")

        mock_client = MagicMock()
        mock_client.access_secret_version.side_effect = RuntimeError("GCP 403 Forbidden")

        resolver._client = mock_client
        resolver._client_initialized = True

        val = resolver.resolve("TEST_FALLBACK_KEY")
        # Should gracefully return the environment variable fallback
        self.assertEqual(val, "env_fallback_value")


if __name__ == "__main__":
    unittest.main()
