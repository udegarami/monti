"""Flask adapter for the separate workstation camera monitor."""

import asyncio
from datetime import datetime, timezone
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock, Thread

from flask import Blueprint, current_app, jsonify, request

camera = Blueprint("workstation_camera", __name__, url_prefix="/workstation-camera")
MAX_REQUEST = 3 * 1024 * 1024
runtime_lock = Lock()


def latest_description(session_id):
    """Reuse only a recent observation from this browser's active session."""
    if not session_id or not runtime.cache_info().currsize:
        return ""
    _, monitor, loop = runtime()

    async def read():
        state = monitor.state
        frame = state.get("frame")
        if state["session_id"] != session_id or state["status"] != "watching" or not frame:
            return ""
        captured_at = datetime.fromisoformat(frame["captured_at"])
        age = (datetime.now(timezone.utc) - captured_at).total_seconds()
        return state["description"] if 0 <= age <= 10 else ""

    pending = asyncio.run_coroutine_threadsafe(read(), loop)
    try:
        return pending.result(timeout=0.2)
    except TimeoutError:
        pending.cancel()
        return ""


@lru_cache(maxsize=1)
def runtime():
    from workstation_vision.domain import Store
    from workstation_vision.monitor import LiveMonitor
    from workstation_vision.providers import LocalModels
    from workstation_vision.settings import Settings

    package = Path(__file__).parent / "workstation_vision"
    state_dir = Path(os.environ.get("MONTI_CAMERA_STATE_DIR", Path.home() / ".monti-workstation"))
    state_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        db_path=state_dir / "camera.sqlite3",
        seed_path=package / "saarpolygon.json",
        media_path=state_dir / "media",
        ollama_url=os.getenv("MONTI_CAMERA_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        vlm_model=os.getenv("MONTI_CAMERA_VLM", "qwen3-vl:4b-instruct").strip(),
        decision_model=os.getenv("MONTI_CAMERA_COACH", "gemma4:e2b").strip(),
    )
    store = Store(settings.db_path, settings.seed_path)
    monitor = LiveMonitor(settings, LocalModels(settings))
    loop = asyncio.new_event_loop()
    Thread(target=loop.run_forever, name="monti-workstation-camera", daemon=True).start()
    return store, monitor, loop


@camera.post("/<any(start,frame,stop):action>")
def camera_action(action):
    if not request.is_json:
        return jsonify(error="JSON erwartet."), 415
    if request.content_length is None or request.content_length > MAX_REQUEST:
        return jsonify(error="Das Kamerabild ist zu groß."), 413
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Ungültige Kamera-Anfrage."), 400

    try:
        from workstation_vision.domain import DomainError
        from workstation_vision.providers import ProviderError, decode_image
    except ImportError:
        return jsonify(error="Installiere zuerst requirements-camera.txt."), 503

    async def process():
        if action == "start":
            return monitor.start(store.get_state())
        session_id = data.get("session_id")
        if not isinstance(session_id, str):
            raise ValueError("Die Kamera-Sitzung fehlt.")
        if action == "stop":
            return monitor.stop(session_id)
        sequence = data.get("sequence")
        if type(sequence) is not int or sequence < 0:
            raise ValueError("Ungültige Bildnummer.")
        timestamp = data.get("captured_at")
        image = data.get("image")
        if not isinstance(timestamp, str) or not isinstance(image, str):
            raise ValueError("Bild und Aufnahmezeit sind erforderlich.")
        captured_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if captured_at.tzinfo is None or not -5 <= (datetime.now(timezone.utc) - captured_at).total_seconds() <= 20:
            raise ValueError("Das Kamerabild ist veraltet.")
        frame = decode_image(image)
        return await monitor.process(session_id, sequence, captured_at, frame, store.get_state()["session"]["id"])

    try:
        with runtime_lock:
            store, monitor, loop = runtime()
        return jsonify(asyncio.run_coroutine_threadsafe(process(), loop).result())
    except DomainError as error:
        return jsonify(error=str(error)), error.status_code
    except ProviderError as error:
        return jsonify(error=str(error)), 503
    except ValueError as error:
        return jsonify(error=str(error)), 422
    except Exception:
        current_app.logger.exception("Workstation camera failed")
        return jsonify(error="Die Arbeitsplatzanalyse ist momentan nicht verfügbar."), 500
