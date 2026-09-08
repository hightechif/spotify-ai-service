import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Central configuration and environment resolution for Spotify AI Service."""

    base_dir: str
    server_dir: str
    python_path: str
    hf_token: str
    hf_base_url: str
    hf_model: str

    @classmethod
    def load(cls) -> "Settings":
        # Resolve repo root relative to app/config.py (2 levels up)
        base_dir = str(Path(__file__).resolve().parents[2])
        server_dir = os.getenv("SPOTIFY_MCP_SERVER_DIR", os.path.join(base_dir, "spotify-mcp-server"))
        python_path = os.getenv("SPOTIFY_MCP_PYTHON_PATH", os.path.join(server_dir, ".venv", "bin", "python"))

        hf_token = os.getenv("HF_TOKEN", "")
        hf_base_url = os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1")
        hf_model = os.getenv("HF_MODEL", "Qwen/Qwen3.8-27B:ovhcloud")

        return cls(
            base_dir=base_dir,
            server_dir=server_dir,
            python_path=python_path,
            hf_token=hf_token,
            hf_base_url=hf_base_url,
            hf_model=hf_model,
        )

    def validate_llm_token(self) -> None:
        """Validates that a legitimate Hugging Face token is provided."""
        if not self.hf_token or self.hf_token == "your_huggingface_token_here":
            raise ValueError(
                "HF_TOKEN environment variable is not set. "
                "Please configure your Hugging Face token in .env."
            )


settings = Settings.load()
