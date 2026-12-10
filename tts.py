import os
import subprocess
import sys
import threading
import wave

import yaml


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

_voice = None
_voice_lock = threading.Lock()


def load_browser_voice():
    global _voice
    with _voice_lock:
        if _voice is None:
            from piper import PiperVoice

            model_path = CONFIG["tts"]["voice"]
            if not model_path.endswith(".onnx"):
                model_path += ".onnx"
            _voice = PiperVoice.load(os.path.join(BASE_DIR, model_path))
        return _voice


def synthesize_browser_speech(text, output_path):
    """Reuse the local Piper model for browser speech segments."""
    voice = load_browser_voice()
    with _voice_lock:
        with wave.open(str(output_path), "wb") as audio_file:
            voice.synthesize_wav(text, audio_file)


def text_to_speech(text, output_path):
    print("\nPiper erstellt Audio...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "piper",
            "-m",
            CONFIG["tts"]["voice"],
            "-f",
            output_path,
            "--",
            text
        ],
        check=True
    )

    return output_path
