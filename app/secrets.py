import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger("spotify-ai-service.secrets")


class SecretResolver:
    """Resolves configuration secrets from Google Cloud Secret Manager with local fallback.

    When running on Google Cloud (e.g., Cloud Run), setting GCP_PROJECT_ID enables
    fetching secrets dynamically from Secret Manager. In local development or when
    GCP_PROJECT_ID is omitted, it falls back seamlessly to standard environment
    variables and .env values.
    """

    def __init__(self, project_id: Optional[str] = None):
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID")
        self._client: Optional[Any] = None
        self._client_initialized = False

    def _get_client(self) -> Optional[Any]:
        if not self._client_initialized:
            self._client_initialized = True
            if self.project_id:
                try:
                    from google.cloud import secretmanager  # type: ignore

                    self._client = secretmanager.SecretManagerServiceClient()
                    logger.info("Initialized Google Cloud Secret Manager client for project: %s", self.project_id)
                except ImportError:
                    logger.warning(
                        "google-cloud-secret-manager package not installed. Falling back to environment variables."
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to initialize SecretManagerServiceClient: %s. Falling back to environment variables.",
                        e,
                    )
        return self._client

    def resolve(self, secret_name: str, default: str = "") -> str:
        """Resolves a secret value by name.

        Attempts GCP Secret Manager first if configured, otherwise returns os.getenv(secret_name, default).
        """
        client = self._get_client()
        if client and self.project_id:
            try:
                name = f"projects/{self.project_id}/secrets/{secret_name}/versions/latest"
                response = client.access_secret_version(request={"name": name})
                val = response.payload.data.decode("UTF-8").strip()
                if val:
                    return val
            except Exception as e:
                logger.warning(
                    "Error fetching secret '%s' from GCP Secret Manager (%s). Falling back to environment.",
                    secret_name,
                    e,
                )

        # Fallback to local environment variable
        return os.getenv(secret_name, default)

    def get_provider_status(self) -> Dict[str, Any]:
        """Returns diagnostic status of the secrets provider."""
        return {
            "provider": "gcp_secret_manager" if (self.project_id and self._get_client()) else "environment",
            "gcp_project_id": self.project_id,
            "secret_manager_connected": bool(self._get_client()),
        }


# Global default resolver
default_resolver = SecretResolver()
