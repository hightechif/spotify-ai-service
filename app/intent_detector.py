import re
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class FastPathIntent:
    """Represents a matched reflexive playback control intent."""

    tool_name: str
    tool_args: Dict[str, Any]
    confirmation_message: str
    action_type: str


class FastPathDetector:
    """Deterministic pattern matcher for reflexive playback commands.

    Bypasses Cloud LLM inference for standard actions like pause, resume,
    skip next/previous, and volume setting, dropping execution latency to <100ms.
    """

    # Exact or simple command regex patterns (case-insensitive, normalized whitespace)
    PAUSE_REGEX = re.compile(
        r"^(pause|stop|halt)(\s+(the\s+)?(music|song|playback|track|audio))?$",
        re.IGNORECASE,
    )

    RESUME_REGEX = re.compile(
        r"^(resume|unpause|continue)(\s+(the\s+)?(music|song|playback|track|audio))?$|^play(\s+(the\s+)?(music|song|playback|track|audio))?$",
        re.IGNORECASE,
    )

    NEXT_REGEX = re.compile(
        r"^(skip|next)(\s+(the\s+)?(song|track|music))?$|^skip\s+next$",
        re.IGNORECASE,
    )

    PREV_REGEX = re.compile(
        r"^(previous|prev|back)(\s+(the\s+)?(song|track|music))?$|^skip\s+(back|previous|prev)$|^replay(\s+(the\s+)?(song|track))?$",
        re.IGNORECASE,
    )

    VOLUME_LEVEL_REGEX = re.compile(
        r"^(?:set\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*%?$|^volume\s*:\s*(\d{1,3})\s*%?$",
        re.IGNORECASE,
    )

    MUTE_REGEX = re.compile(
        r"^mute(\s+(the\s+)?(music|audio|sound|volume))?$",
        re.IGNORECASE,
    )

    @classmethod
    def detect(cls, query: str) -> Optional[FastPathIntent]:
        """Analyzes query string. Returns FastPathIntent if matched, otherwise None."""
        if not query:
            return None

        # Clean query: strip trailing punctuation and excess whitespace
        clean_text = re.sub(r"[\.!\?]+$", "", query.strip()).strip()
        clean_text = re.sub(r"\s+", " ", clean_text)

        if not clean_text:
            return None

        # 1. Pause intent
        if cls.PAUSE_REGEX.match(clean_text):
            return FastPathIntent(
                tool_name="pause_playback",
                tool_args={},
                confirmation_message="Playback paused.",
                action_type="pause",
            )

        # 2. Resume / Play generic intent
        if cls.RESUME_REGEX.match(clean_text):
            return FastPathIntent(
                tool_name="resume_playback",
                tool_args={},
                confirmation_message="Playback resumed.",
                action_type="resume",
            )

        # 3. Next / Skip intent
        if cls.NEXT_REGEX.match(clean_text):
            return FastPathIntent(
                tool_name="skip_next",
                tool_args={},
                confirmation_message="Skipped to next track.",
                action_type="next",
            )

        # 4. Previous / Back intent
        if cls.PREV_REGEX.match(clean_text):
            return FastPathIntent(
                tool_name="skip_previous",
                tool_args={},
                confirmation_message="Skipped to previous track.",
                action_type="previous",
            )

        # 5. Mute intent
        if cls.MUTE_REGEX.match(clean_text):
            return FastPathIntent(
                tool_name="set_volume",
                tool_args={"volume_percent": 0},
                confirmation_message="Volume muted (0%).",
                action_type="volume",
            )

        # 6. Set volume percentage intent
        vol_match = cls.VOLUME_LEVEL_REGEX.match(clean_text)
        if vol_match:
            val_str = vol_match.group(1) or vol_match.group(2)
            try:
                level = max(0, min(100, int(val_str)))
                return FastPathIntent(
                    tool_name="set_volume",
                    tool_args={"volume_percent": level},
                    confirmation_message=f"Volume set to {level}%.",
                    action_type="volume",
                )
            except ValueError:
                pass

        # Not a fast-path reflexive command; falls through to LLM agent
        return None
