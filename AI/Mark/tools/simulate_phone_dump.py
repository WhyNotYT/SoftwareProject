#!/usr/bin/env python3
"""Stream a recorded dump into a live server exactly as the Android app would (test tool).

Useful to exercise `server_tapnet_v10_cpu.py` (or the recording server) without the phone:

    cd AI
    .venv/bin/python Mark/tools/simulate_phone_dump.py \
        --csv Mark/recordings2/fft/motion_sensors/right/0005.csv \
        --wav Mark/recordings2/fft/mic/right/0005.wav --port 5099 --speed 6

It sends the sensor rows and the WAV (re-chunked to 100 ms) in timestamp order over TCP.
"""

from __future__ import annotations

import argparse
import base64
import csv
import socket
import sys
import time
import wave
from pathlib import Path

import numpy as np

AI_DIR = Path(__file__).resolve().parent.parent.parent
# A fresh epoch per run: the server's cooldown compares *data* timestamps, so two runs that shared
# an epoch would suppress each other.
BASE_NS = None
MIC_RATE = 16000
CHUNK_MS = 100


def trigger_time(rows, csv_path):
    """The dump's trigger time: the sidecar's t_detect_ns, else the middle of the IMU window.

    The app sends audio for the *trigger* (the old server recorded mic from the trigger time), so
    the simulator has to place the WAV the same way or the server sees a shifted window.
    """
    sidecar = Path(csv_path).with_suffix(".json")
    if sidecar.is_file():
        import json
        try:
            with open(sidecar, encoding="utf-8") as handle:
                return int(json.load(handle)["t_detect_ns"])
        except (KeyError, ValueError):
            pass
    accel = [r[0] for r in rows if r[1] == "accel"]
    return int(round((min(accel) + max(accel)) / 2))


def read_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 5 or row[0] == "t_ns":
                continue
            if row[1] not in ("accel", "gyro", "mag"):
                continue
            try:
                rows.append((int(row[0]), row[1], float(row[2]), float(row[3]), float(row[4])))
            except ValueError:
                continue
    rows.sort(key=lambda r: r[0])
    return rows


def read_wav(path):
    with wave.open(str(path), "rb") as handle:
        channels, rate, frames = handle.getnchannels(), handle.getframerate(), handle.getnframes()
        raw = handle.readframes(frames)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, channels)
    if channels == 1:
        data = np.repeat(data, 2, axis=1)
    return data, rate


def stream(csv_path, wav_path, host="127.0.0.1", port=5099, speed=6.0, keep_open=1.0):
    rows = read_rows(csv_path)
    mic, rate = read_wav(wav_path)
    if len(rows) == 0:
        raise SystemExit("no sensor rows")
    t_first = rows[0][0]
    base = time.time_ns()                        # fresh epoch per run
    offset = base - t_first

    messages = [(row[0] + offset, "s", (row[0] + offset, row[1], row[2], row[3], row[4]))
                for row in rows]
    chunk_frames = int(MIC_RATE * CHUNK_MS / 1000)
    # the app sends audio from the trigger time (the recorder captured it that way)
    mic_start = trigger_time(rows, csv_path) + offset
    for start in range(0, len(mic), chunk_frames):
        block = mic[start:start + chunk_frames]
        if len(block) == 0:
            break
        timestamp = mic_start + int(round(start * 1e9 / rate))
        pcm = np.clip(np.rint(block), -32768, 32767).astype("<i2").tobytes()
        messages.append((timestamp, "m", (timestamp, pcm)))
    messages.sort(key=lambda m: (m[0], 0 if m[1] == "s" else 1))

    sock = socket.create_connection((host, port), timeout=10)
    wall = None
    for timestamp, kind, payload in messages:
        if speed > 0:
            if wall is None:
                wall = time.monotonic()
            target = wall + (timestamp - messages[0][0]) / 1e9 / speed
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, 0.2))
        if kind == "s":
            ts, sensor, x, y, z = payload
            sock.sendall(f"{ts},{sensor},{x:.9g},{y:.9g},{z:.9g}\n".encode())
        else:
            ts, pcm = payload
            sock.sendall(f"MIC,{ts},{MIC_RATE},{base64.b64encode(pcm).decode()}\n".encode())
    if keep_open > 0:
        time.sleep(keep_open)
    sock.settimeout(0.5)
    responses = []
    try:
        while True:
            data = sock.recv(4096)
            if not data:
                break
            responses.append(data.decode("utf-8", "replace").strip())
    except OSError:
        pass
    sock.close()
    return responses


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--wav", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5099,
                        help="5099 by default so a test never hits a live server on 5000")
    parser.add_argument("--speed", type=float, default=6.0)
    args = parser.parse_args()
    print(f"streaming {Path(args.csv).name} + {Path(args.wav).name} to {args.host}:{args.port}")
    responses = stream(args.csv, args.wav, args.host, args.port, args.speed)
    print(f"server responses: {responses}")


if __name__ == "__main__":
    main()
