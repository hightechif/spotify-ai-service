import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

import sys

from app.secrets import default_resolver

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Central configuration and environment resolution for Spotify AI Service."""

    mcp_url: str
    hf_token: str
    hf_base_url: str
    hf_model: str
    base_dir: str = ""
    server_dir: str = ""
    python_path: str = ""
    gcp_project_id: str = ""

    @classmethod
    def load(cls) -> "Settings":
        # Resolve repo root relative to app/config.py (2 levels up)
        base_dir = str(Path(__file__).resolve().parents[2])
        mcp_url = os.getenv("SPOTIFY_MCP_URL", "http://127.0.0.1:8001/sse")
        server_dir = os.getenv("SPOTIFY_MCP_SERVER_DIR", os.path.join(base_dir, "spotify-mcp-server"))
        default_venv_python = os.path.join(server_dir, ".venv", "bin", "python")
        python_path = os.getenv(
            "SPOTIFY_MCP_PYTHON_PATH",
            default_venv_python if os.path.exists(default_venv_python) else sys.executable,
        )

        gcp_project_id = os.getenv("GCP_PROJECT_ID", "")
        # Resolve sensitive credentials via SecretResolver (GCP Secret Manager -> local fallback)
        hf_token = default_resolver.resolve("HF_TOKEN", default="")
        hf_base_url = os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1")
        hf_model = os.getenv("HF_MODEL", "Qwen/Qwen3.8-27B:ovhcloud")

        return cls(
            mcp_url=mcp_url,
            hf_token=hf_token,
            hf_base_url=hf_base_url,
            hf_model=hf_model,
            base_dir=base_dir,
            server_dir=server_dir,
            python_path=python_path,
            gcp_project_id=gcp_project_id,
        )

    def validate_llm_token(self) -> None:
        """Validates that a legitimate Hugging Face token is provided."""
        if not self.hf_token or self.hf_token == "your_huggingface_token_here":
            raise ValueError(
                "HF_TOKEN environment variable is not set. "
                "Please configure your Hugging Face token in .env."
            )


settings = Settings.load()
