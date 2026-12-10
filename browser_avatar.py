import atexit
import csv
import os
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory

import numpy as np


SDK = Path(__file__).resolve().parent / "Audio2Face-3D-SDK"
BUILD = SDK / "_build" / "release"
EXPORTER = BUILD / "audio2face-sdk/source/samples/sample-a2f-executor/monti-export.exe"
MODEL = SDK / "_data/audio2face-models/audio2face-3d-v2.3-mark"
_worker = None
_worker_messages = None
_worker_lock = threading.Lock()


def exporter_environment():
    cuda = Path(os.environ.get("CUDA_PATH_V12_9") or r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9")
    tensorrt = SDK / "TensorRT-10.13.0.35"
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(map(str, [
        BUILD / "audio2x-sdk/bin", cuda / "bin", tensorrt / "lib", tensorrt / "bin", env["PATH"],
    ]))
    return env


@atexit.register
def stop_exporter():
    global _worker
    if _worker is not None:
        if _worker.poll() is None:
            _worker.kill()
        _worker.wait()
        _worker.stdin.close()
        _worker.stdout.close()
        _worker = None


def read_worker_messages(process, messages):
    try:
        for line in process.stdout:
            message = line.strip()
            if message in ("MONTI_READY", "MONTI_DONE"):
                messages.put(message)
    except (OSError, ValueError):
        pass
    finally:
        messages.put(None)


def wait_for_worker(expected):
    try:
        message = _worker_messages.get(timeout=120)
    except Empty as error:
        raise TimeoutError("Audio2Face worker did not respond") from error
    if message != expected:
        raise RuntimeError(f"Audio2Face worker stopped while waiting for {expected}")


def export_frames(audio, output):
    global _worker, _worker_messages
    with _worker_lock:
        try:
            if _worker is None or _worker.poll() is not None:
                stop_exporter()
                _worker = subprocess.Popen(
                    [str(EXPORTER), str(MODEL / "model.json"), "--worker"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    env=exporter_environment(), text=True, encoding="utf-8", errors="replace",
                )
                _worker_messages = Queue()
                threading.Thread(
                    target=read_worker_messages, args=(_worker, _worker_messages), daemon=True,
                ).start()
                wait_for_worker("MONTI_READY")
            _worker.stdin.write(f"{audio}\n{output}\n")
            _worker.stdin.flush()
            wait_for_worker("MONTI_DONE")
        except (OSError, RuntimeError) as error:
            stop_exporter()
            print(f"Audio2Face worker unavailable, retrying this clip: {error}", flush=True)
            subprocess.run(
                [str(EXPORTER), str(MODEL / "model.json"), str(audio), str(output)],
                check=True, timeout=120, capture_output=True, env=exporter_environment(),
            )


@lru_cache(maxsize=1)
def blendshape_names():
    with np.load(MODEL / "bs_skin.npz") as data:
        return [name.decode() for name in data["poseNames"][1:]]


def animate_reply(wav):
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        source = folder / "reply.wav"
        audio = folder / "mono.wav"
        output = folder / "frames.csv"
        source.write_bytes(wav)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source),
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio)],
            check=True, timeout=30, capture_output=True,
        )
        export_frames(audio, output)
        names = blendshape_names()
        with output.open(newline="") as file:
            frames = [[int(row[0]) / 16000, *map(float, row[1:])] for row in csv.reader(file)]
        if not frames or any(len(frame) != len(names) + 1 for frame in frames):
            raise ValueError("Invalid Audio2Face frame output")
        frames.sort(key=lambda frame: frame[0])
        return {"names": names, "frames": frames}
