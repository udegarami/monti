import os
import time

import numpy as np
import pyaudiowpatch as pyaudio
from openwakeword.model import Model


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "wakeword_models")

WAKEWORD_MODEL = os.path.join(
    MODEL_DIR,
    "hey_monti.onnx"
)

MELSPEC_MODEL = os.path.join(
    MODEL_DIR,
    "melspectrogram.onnx"
)

EMBEDDING_MODEL = os.path.join(
    MODEL_DIR,
    "embedding_model.onnx"
)


class WakeWordDetector:

    def __init__(
        self,
        threshold=0.95,
        required_detections=3,
        cooldown=2.0
    ):

        self.threshold = threshold
        self.required_detections = required_detections
        self.cooldown = cooldown

        self.consecutive_detections = 0
        self.last_detection_time = 0.0

        # -------------------------------------------------
        # Check model files
        # -------------------------------------------------

        for model_path in [
            WAKEWORD_MODEL,
            MELSPEC_MODEL,
            EMBEDDING_MODEL
        ]:

            if not os.path.exists(model_path):

                raise FileNotFoundError(
                    f"Wake-Word-Modell nicht gefunden: "
                    f"{model_path}"
                )

        # -------------------------------------------------
        # Load model
        # -------------------------------------------------

        print(
            "Lade Wake-Word-Modell...",
            flush=True
        )

        self.model = Model(
            wakeword_models=[
                WAKEWORD_MODEL
            ],
            melspec_model_path=MELSPEC_MODEL,
            embedding_model_path=EMBEDDING_MODEL,
            inference_framework="onnx",
        )

        print(
            "Wake-Word-Modell geladen.",
            flush=True
        )

        # -------------------------------------------------
        # Audio
        # -------------------------------------------------

        self.audio = None
        self.stream = None


    # =====================================================
    # START MICROPHONE
    # =====================================================

    def start(self):

        if self.stream is not None:
            return

        if self.audio is None:
            self.audio = pyaudio.PyAudio()
        self.stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=1280
        )


    # =====================================================
    # GET WAKE WORD SCORE
    # =====================================================

    def get_score(self):

        if self.stream is None:
            self.start()

        data = self.stream.read(
            1280,
            exception_on_overflow=False
        )

        audio_data = np.frombuffer(
            data,
            dtype=np.int16
        )

        return self.score(audio_data)

    def score(self, audio_data):
        prediction = self.model.predict(audio_data)
        if not prediction:
            return 0.0

        return max(
            prediction.values()
        )


    # =====================================================
    # LISTEN
    # =====================================================

    def listen(self):
        return self.detect_score(self.get_score())

    def detect_score(self, score):
        current_time = time.time()

        # -------------------------------------------------
        # Cooldown
        # -------------------------------------------------

        if (
            current_time -
            self.last_detection_time
            < self.cooldown
        ):

            self.consecutive_detections = 0

            return False


        # -------------------------------------------------
        # Confidence check
        # -------------------------------------------------

        if score >= self.threshold:

            self.consecutive_detections += 1

        else:

            self.consecutive_detections = 0


        # -------------------------------------------------
        # Confirm wake word
        # -------------------------------------------------

        if (
            self.consecutive_detections
            >= self.required_detections
        ):

            self.consecutive_detections = 0

            self.last_detection_time = (
                current_time
            )

            return True


        return False


    # =====================================================
    # STOP
    # =====================================================

    def pause(self):

        """
        Mikrofon freigeben, solange der Browser
        selbst aufnimmt oder Antwort-Audio abspielt.

        Der Stream wird geschlossen, nicht nur
        gestoppt, damit das Gerät nicht weiter
        in einen PyAudio-Puffer schreibt.
        """

        self.consecutive_detections = 0

        if self.stream is None:
            return

        try:
            self.stream.stop_stream()
        except Exception:
            pass

        try:
            self.stream.close()
        except Exception:
            pass

        self.stream = None


    def resume(self):

        """
        Nach der Browser-Aufnahme neu öffnen und
        bereits gepufferte Frames verwerfen.

        Sonst bewertet das Modell nach der Pause
        Audio, das noch aus der vorherigen
        Aufnahme oder aus der TTS-Wiedergabe stammt.
        """

        self.consecutive_detections = 0

        self.start()

        if self.stream is not None:

            try:

                available = self.stream.get_read_available()

                # Mindestens 4 Frames (320 ms) lesen,
                # auch wenn der Puffer noch leer wirkt.
                # Sonst landet der Ausklang der
                # vorherigen Aufnahme im Modell.
                discard = max(
                    available,
                    1280 * 4
                )

                while discard >= 1280:

                    self.stream.read(
                        1280,
                        exception_on_overflow=False
                    )

                    discard -= 1280

            except Exception:
                pass

        reset_model = getattr(
            self.model,
            "reset",
            None
        )

        if callable(reset_model):

            try:
                reset_model()
            except Exception:
                pass


    def stop(self):

        if self.stream is not None:

            self.stream.stop_stream()

            self.stream.close()

            self.stream = None

        if self.audio is not None:
            self.audio.terminate()
            self.audio = None
