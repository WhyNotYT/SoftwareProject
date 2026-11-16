#!/usr/bin/env python3
"""Headless fake Android phone: stream a recorded CSV + WAV to the server over TCP (Phase 1, 1.3).

It speaks the same protocol as the app:

    <t_ns>,accel,<x>,<y>,<z>
    <t_ns>,gyro,<x>,<y>,<z>
    <t_ns>,mag,<x>,<y>,<z>
    MIC,<chunk_start_ns>,16000,<base64 interleaved PCM16 stereo>
    CMD,REMOVE_LAST            (optional)

The WAV is resampled to 16 kHz when needed (the legacy examples are 192 kHz) and cut into chunks, and
every message is sent in timestamp order, so the server sees the same interleaving it would see from
a phone.  Timing can be sped up: `--speed 8` sends 8 s of data per second of wall clock.

Usage
-----
    cd AI
    # stream one legacy slide example (192 kHz -> 16 kHz) into a server on localhost
    .venv/bin/python Mark/tools/fake_phone.py \\
        --csv Mark/SlideExamples/tap_slide_5.csv --wav Mark/SlideExamples/tap_slide_5.wav \\
        --slide-mode --speed 8

    # stream one tap dump
    .venv/bin/python Mark/tools/fake_phone.py \\
        --csv Mark/recordings/fft/motion_sensors/right/0001.csv \\
        --wav Mark/recordings/fft/mic/right/0001.wav --speed 8

    # send an undo request after the file
    .venv/bin/python Mark/tools/fake_phone.py ... --remove-last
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

MARK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MARK_DIR))

from slide_detector import (      # noqa: E402
    MIC_SAMPLE_RATE_HZ,
    array_to_pcm16,
    load_wav_stereo,
    resample_to_16k,
)

# Defaults used to lay a recording out on a synthetic timeline.
BASE_NS = 2_000_000_000_000_000        # arbitrary but positive Android-style epoch
DEFAULT_MIC_OFFSET_MS = 0.0


def read_sensor_rows(csv_path: Path):
    """Rows as (t_ns, sensor, x, y, z), plus the audio_start timestamp when the file has one."""
    rows = []
    audio_start_ns = None
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 2:
                continue
            sensor = row[1]
            if sensor == "audio_start":
                audio_start_ns = int(row[0])
                continue
            if sensor in ("marker", "sensor"):
                continue
            if sensor not in ("accel", "gyro", "mag"):
                continue
            try:
                rows.append((int(row[0]), sensor, float(row[2]), float(row[3]), float(row[4])))
            except (ValueError, IndexError):
                continue
    rows.sort(key=lambda item: item[0])
    return rows, audio_start_ns


def load_audio(wav_path: Path):
    """Return (samples float64 (n,2), rate)."""
    audio, rate = load_wav_stereo(wav_path)
    if audio.shape[1] == 1:                      # mono -> duplicate
        audio = np.repeat(audio, 2, axis=1)
    return audio, rate


def build_stream(rows, audio, audio_rate, mic_t0_ns, chunk_ms, base_ns, speed,
                 mic_offset_ms=DEFAULT_MIC_OFFSET_MS):
    """Interleave sensor rows and microphone chunks on one timeline, in send order."""
    audio16 = resample_to_16k(audio, audio_rate, MIC_SAMPLE_RATE_HZ)
    chunk_frames = max(1, int(round(MIC_SAMPLE_RATE_HZ * chunk_ms / 1000.0)))

    # Shift the recording so that its first timestamp is base_ns.
    t_first = min([row[0] for row in rows] + [mic_t0_ns])
    offset_ns = base_ns - t_first
    mic_start_ns = mic_t0_ns + offset_ns + int(round(mic_offset_ms * 1e6))

    messages = []
    for t_ns, sensor, x, y, z in rows:
        messages.append((t_ns + offset_ns, "sensor", (t_ns + offset_ns, sensor, x, y, z)))

    for start in range(0, len(audio16), chunk_frames):
        block = audio16[start:start + chunk_frames]
        if len(block) == 0:
            continue
        chunk_start_ns = mic_start_ns + int(round(start * 1e9 / MIC_SAMPLE_RATE_HZ))
        pcm = array_to_pcm16(block)
        messages.append((chunk_start_ns, "mic", (chunk_start_ns, MIC_SAMPLE_RATE_HZ, pcm)))

    messages.sort(key=lambda item: (item[0], 0 if item[1] == "sensor" else 1))
    return messages, offset_ns


def send_stream(host, port, messages, speed=1.0, connect_timeout=10.0, keep_open=0.5):
    """Send the built messages over TCP, paced by their timestamps / speed."""
    sock = socket.create_connection((host, port), timeout=connect_timeout)
    sock.settimeout(0.2)
    responses = []

    def drain():
        while True:
            try:
                data = sock.recv(4096)
            except (socket.timeout, BlockingIOError):
                return
            except OSError:
                return
            if not data:
                return
            for line in data.decode("utf-8", "replace").splitlines():
                if line.strip():
                    responses.append(line.strip())

    t0_wall = None
    t0_stream = None
    sent = 0
    for t_ns, kind, payload in messages:
        if speed > 0:
            if t0_wall is None:
                t0_wall = time.monotonic()
                t0_stream = t_ns
            target = t0_wall + (t_ns - t0_stream) / 1e9 / speed
            now = time.monotonic()
            if target > now:
                drain()
                time.sleep(min(target - now, 0.25))
        if kind == "sensor":
            ts, sensor, x, y, z = payload
            line = f"{ts},{sensor},{x:.9g},{y:.9g},{z:.9g}\n"
        else:
            ts, rate, pcm = payload
            line = f"MIC,{ts},{rate},{base64.b64encode(pcm).decode('ascii')}\n"
        try:
            sock.sendall(line.encode("utf-8"))
            sent += 1
        except OSError as error:
            print(f"  send failed after {sent} messages: {error}")
            break

    if keep_open > 0:
        deadline = time.monotonic() + keep_open
        while time.monotonic() < deadline:
            drain()
            time.sleep(0.05)
    drain()
    try:
        sock.close()
    except OSError:
        pass
    return sent, responses


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="motion-sensor CSV of the recording")
    parser.add_argument("--wav", required=True, help="microphone WAV of the recording")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5099,
                        help="server port; defaults to 5099 so a test never hits the live server "
                             "on 5000 by accident (pass --port 5000 explicitly for that)")
    parser.add_argument("--speed", type=float, default=8.0,
                        help="playback speed (1 = real time, 0 = as fast as possible)")
    parser.add_argument("--chunk-ms", type=float, default=100.0, help="microphone chunk duration")
    parser.add_argument("--mic-offset-ms", type=float, default=DEFAULT_MIC_OFFSET_MS,
                        help="shift the audio timeline relative to the IMU timeline")
    parser.add_argument("--remove-last", action="store_true", help="send CMD,REMOVE_LAST afterwards")
    parser.add_argument("--repeat", type=int, default=1, help="stream the file N times")
    parser.add_argument("--keep-open", type=float, default=0.5,
                        help="seconds to keep reading responses after the last message")
    args = parser.parse_args()

    csv_path, wav_path = Path(args.csv), Path(args.wav)
    if not csv_path.is_file():
        raise SystemExit(f"missing CSV: {csv_path}")
    if not wav_path.is_file():
        raise SystemExit(f"missing WAV: {wav_path}")

    rows, audio_start_ns = read_sensor_rows(csv_path)
    if not rows:
        raise SystemExit(f"no sensor rows in {csv_path}")
    audio, audio_rate = load_audio(wav_path)
    mic_t0_ns = audio_start_ns if audio_start_ns is not None else rows[0][0]

    print(f"file      : {csv_path.name} + {wav_path.name}")
    print(f"IMU       : {len(rows)} rows, {rows[0][1]}..{rows[-1][1]}, "
          f"duration {(rows[-1][0] - rows[0][0]) / 1e9:.3f} s")
    print(f"audio     : {audio.shape[0]} frames @ {audio_rate} Hz "
          f"({audio.shape[0] / audio_rate:.3f} s) -> 16 kHz")
    print(f"mic t0    : {mic_t0_ns} ({'audio_start row' if audio_start_ns is not None else 'first IMU row'})")
    print(f"server    : {args.host}:{args.port}   speed {args.speed:g}x   chunk {args.chunk_ms:g} ms")
    if args.port == 5000:
        print("NOTE: port 5000 is the server's default.  Any recording it saves goes into the")
        print("      SERVER's own --recordings-dir and its currently selected mode.")

    for run in range(max(1, args.repeat)):
        messages, _offset = build_stream(
            rows, audio, audio_rate, mic_t0_ns, args.chunk_ms,
            BASE_NS + run * 60_000_000_000, args.speed, args.mic_offset_ms)
        print(f"run {run + 1}/{args.repeat}: sending {len(messages)} messages "
              f"({sum(1 for m in messages if m[1] == 'mic')} mic chunks) ...", flush=True)
        sent, responses = send_stream(args.host, args.port, messages, args.speed,
                                      keep_open=args.keep_open)
        print(f"  sent {sent} messages; responses: {responses}")
        if args.remove_last:
            with socket.create_connection((args.host, args.port), timeout=10.0) as sock:
                sock.sendall(b"CMD,REMOVE_LAST\n")
                sock.settimeout(2.0)
                try:
                    print(f"  remove-last response: {sock.recv(4096).decode().strip()}")
                except OSError:
                    print("  remove-last: no response")


if __name__ == "__main__":
    main()
