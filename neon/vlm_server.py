"""
vlm_server.py

Zweiter Server fuer Monti (eigenes Terminal starten).

Routes:
  /stream   -> Live-Bild ca. 30 FPS (fuer die Webseite)
  /frame    -> ein JPEG (Fallback)
  /analyze  -> Bild beschreiben (fuer Monti /ask)

Start:
  python vlm_server.py
"""

import base64
import threading
import time

import cv2
import requests
from flask import Flask, Response, jsonify, request
from pupil_labs.realtime_api.simple import discover_one_device


# Ollama Vision
OLLAMA_URL = "http://localhost:11434/api/generate"
VISION_MODEL = "qwen3-vl:4b-instruct"

# Live-Bild: kleiner = schneller
PREVIEW_WIDTH = 640
PREVIEW_QUALITY = 60
FPS = 30

app = Flask(__name__)

print("Connecting to Neon...")
device = discover_one_device(max_search_duration_seconds=10)

if device is None:
    raise RuntimeError("Neon glasses not found")

print("Neon connected!")

# Damit Stream und /analyze die Kamera nicht gleichzeitig lesen
camera_lock = threading.Lock()


def take_jpeg(small=False):
    """Ein Bild von der Brille holen und als JPEG speichern."""

    with camera_lock:
        frame = device.receive_scene_video_frame()
        image = frame.bgr_pixels

        # Fuer den Live-Stream: Bild verkleinern
        if small:
            height, width = image.shape[:2]
            if width > PREVIEW_WIDTH:
                new_height = int(height * PREVIEW_WIDTH / width)
                image = cv2.resize(image, (PREVIEW_WIDTH, new_height))
            quality = PREVIEW_QUALITY
        else:
            quality = 85

        ok, encoded = cv2.imencode(
            ".jpg",
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )

    if not ok:
        return None

    return encoded.tobytes()


def make_stream():
    """Immer wieder Bilder senden (MJPEG)."""

    wait = 1.0 / FPS

    while True:
        start = time.time()
        jpeg = take_jpeg(small=True)

        if jpeg is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg
                + b"\r\n"
            )

        # kurze Pause, damit es ca. 30 FPS sind
        left = wait - (time.time() - start)
        if left > 0:
            time.sleep(left)


@app.get("/stream")
def stream():
    """Live-Video fuer das Frontend."""

    return Response(
        make_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Access-Control-Allow-Origin": "*"},
    )


@app.get("/frame")
def frame():
    """Ein einzelnes Bild (Fallback)."""

    jpeg = take_jpeg(small=True)

    if jpeg is None:
        return jsonify({"error": "Kein Bild"}), 500

    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Access-Control-Allow-Origin": "*"},
    )


@app.post("/analyze")
def analyze():
    """Bild beschreiben und an Monti zurueckgeben."""

    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Question is required"}), 400

    preview = data.get("preview") is True
    jpeg = take_jpeg(small=preview)

    if jpeg is None:
        return jsonify({"error": "Kein Bild"}), 500

    image_b64 = base64.b64encode(jpeg).decode("utf-8")

    prompt = f"""
Du bist Montis visueller Assistent für eine Smartbrille.

Frage: {question}

Beschreibe nur visuelle Informationen, die zur Beantwortung
der Frage relevant sind. Erfinde keine Details.
Antworte auf Deutsch und kurz.
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": VISION_MODEL,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
                "options": {"num_predict": 80 if preview else 160},
            },
            timeout=25 if preview else 120,
        )
        response.raise_for_status()
        visual_context = response.json()["response"]

        return jsonify({
            "question": question,
            "visual_context": visual_context,
        })

    except requests.RequestException as error:
        return jsonify({"error": str(error)}), 502


if __name__ == "__main__":
    try:
        # threaded=True: Stream und Analyze gleichzeitig
        app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)
    finally:
        device.close()
