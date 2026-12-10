import os

import yaml
from faster_whisper import WhisperModel


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

whisper_model = None


def load_model():
    global whisper_model

    if whisper_model is not None:
        return

    stt_config = CONFIG["stt"]

    print("Whisper wird geladen...")

    whisper_model = WhisperModel(
        stt_config["model"],
        device=stt_config["device"],
        compute_type=stt_config["compute_type"]
    )

    print("Whisper ist bereit.")


def transcribe_audio(audio_path):
    """
    Transkribiert eine Audiodatei.
    Wird sowohl für Zwischenstände (während der Aufnahme)
    als auch für die finale Aufnahme verwendet.
    """
    load_model()

    segments, info = whisper_model.transcribe(
        audio_path,
        language=CONFIG["stt"]["language"]
    )

    text = " ".join(
        segment.text for segment in segments
    )

    return text.strip()


def transcribe_wake_phrase(samples):
    load_model()
    segments, _ = whisper_model.transcribe(
        samples, language=CONFIG["stt"]["language"], beam_size=1,
        condition_on_previous_text=False, without_timestamps=True,
    )
    return " ".join(segment.text for segment in segments)
