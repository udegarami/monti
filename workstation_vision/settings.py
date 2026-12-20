"""Environment configuration; no hosted services are used by default."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    db_path: Path = ROOT / "data" / "monti.sqlite3"
    seed_path: Path = ROOT / "data" / "saarpolygon.json"
    media_path: Path = ROOT / "data" / "media"
    ollama_url: str = "http://127.0.0.1:11434"
    vlm_model: str = ""
    decision_model: str = ""
    learning_model: str = ""
    frame_interval: float = 3.0
    speech_cooldown: float = 30.0
    model_timeout: float = 90.0
    record_frames: bool = False
    offline: bool = True  # Hard lock; run.sh --online explicitly unlocks hosted inference.
    whisper_cli: str = ""
    whisper_model: str = ""
    ffmpeg: str = "ffmpeg"
    speech_language: str = "auto"
    # Text LLM for the live coach and spoken answers: "colibri" (OpenAI-compatible) or "ollama".
    llm_backend: str = "ollama"
    colibri_url: str = "http://127.0.0.1:8081/v1"
    colibri_model: str = ""
    colibri_model_dir: str = ""
    colibri_ctx: int = 8192
    # Voice, avatar and knowledge graph (faster-whisper, Piper, sentence-transformers, ArangoDB).
    voice_enabled: bool = False
    voice_config_path: Path = ROOT / "config.yaml"
    # Optional Pupil Labs Neon glasses through the Companion app on the local network (MONTI_NEON=1).
    # Other camera glasses come in through the browser as a webcam; see monti/glasses.py.
    neon_enabled: bool = False
    neon_address: str = ""

    @property
    def text_model(self) -> str:
        """Model id used for text-only roles (live coach, spoken answers)."""
        return self.colibri_model if self.llm_backend == "colibri" else self.decision_model

    @property
    def voice_configured(self) -> bool:
        return self.voice_enabled or self.whisper_cpp_configured

    @property
    def whisper_cpp_configured(self) -> bool:
        return bool(
            self.whisper_cli
            and shutil.which(self.whisper_cli)
            and self.whisper_model
            and Path(self.whisper_model).is_file()
            and shutil.which(self.ffmpeg)
        )

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        return cls(
            db_path=Path(os.getenv("MONTI_DB_PATH", str(ROOT / "data" / "monti.sqlite3"))),
            media_path=Path(os.getenv("MONTI_MEDIA_PATH", str(ROOT / "data" / "media"))),
            ollama_url=os.getenv("MONTI_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
            vlm_model=os.getenv("MONTI_VLM_MODEL", "").strip(),
            decision_model=os.getenv("MONTI_DECISION_MODEL", "").strip(),
            learning_model=os.getenv("MONTI_LEARNING_MODEL", "").strip(),
            frame_interval=max(1.0, float(os.getenv("MONTI_FRAME_INTERVAL", "3"))),
            speech_cooldown=max(5.0, float(os.getenv("MONTI_SPEECH_COOLDOWN", "30"))),
            model_timeout=float(os.getenv("MONTI_MODEL_TIMEOUT", "90")),
            record_frames=os.getenv("MONTI_RECORD_FRAMES", "").strip().lower() in ("1", "true", "yes", "on"),
            offline=os.getenv("MONTI_OFFLINE", "1").strip().lower() not in ("0", "false", "no", "off"),
            whisper_cli=os.getenv("MONTI_WHISPER_CLI", ""),
            whisper_model=os.getenv("MONTI_WHISPER_MODEL", ""),
            ffmpeg=os.getenv("MONTI_FFMPEG", "ffmpeg"),
            speech_language=os.getenv("MONTI_SPEECH_LANGUAGE", "auto"),
            llm_backend=os.getenv("MONTI_LLM_BACKEND", "ollama").strip().lower(),
            colibri_url=os.getenv("MONTI_COLIBRI_URL", "http://127.0.0.1:8081/v1").rstrip("/"),
            colibri_model=os.getenv("MONTI_COLIBRI_MODEL", "").strip(),
            colibri_model_dir=os.getenv("MONTI_COLIBRI_MODEL_DIR", "").strip(),
            colibri_ctx=int(os.getenv("MONTI_COLIBRI_CTX", "8192")),
            voice_enabled=os.getenv("MONTI_VOICE", "1").strip().lower() not in ("0", "false", "no", "off"),
            voice_config_path=Path(os.getenv("MONTI_VOICE_CONFIG", str(ROOT / "config.yaml"))),
            neon_enabled=os.getenv("MONTI_NEON", "0").strip().lower() in ("1", "true", "yes", "on"),
            neon_address=os.getenv("MONTI_NEON_ADDRESS", "").strip(),
        )
