#!/usr/bin/env python3
"""Live TapNet v10 inference on the server CPU, speaking the Android app's protocol.

This is the Phase-2 "run it on the server instead of Unity" script, restricted to the tap model
(`left, right, up, down, front` with `none` rejecting knocks/handling).

It uses **the same TCP protocol as the recording server**, so the unmodified app connects to it:

    <t_ns>,accel,<x>,<y>,<z>            <t_ns>,gyro,...        <t_ns>,mag,...
    MIC,<chunk_start_ns>,16000,<base64 interleaved PCM16 stereo>
    CMD,REMOVE_LAST
    <- TAP_DETECTED / SAMPLE_SAVED / TAP_REMOVED / NO_SAMPLE_TO_REMOVE

Pipeline (identical to training, `tapnet_v10/data.py:build_windows`):

    1. the same FFT-area tap trigger as the recorder decides *when*  (thresholds configurable)
    2. +60 ms of IMU after the trigger -> find the impact (strongest |d accel/dt| in the last 300 ms)
    3. wait for audio up to impact + 330 ms
    4. IMU grid 41 samples (impact -50..+50 ms, 400 Hz) + mic 5280 samples (impact +0..330 ms)
    5. features (NumPy) -> exported NumPy forward -> softmax
    6. accept if the arg-max is a tap class and p >= --threshold, else report `none`

Latency is reported in two parts, because they mean different things:
    compute   = features + forward (what the 200 ms budget refers to)
    data-time = decision time minus the trigger data timestamp (dominated by the 330 ms audio window)

Usage
-----
    cd AI
    .venv/bin/python Mark/tools/server_tapnet_v10_cpu.py                 # live, port 5000
    .venv/bin/python Mark/tools/server_tapnet_v10_cpu.py --port 5099     # another port
    .venv/bin/python Mark/tools/server_tapnet_v10_cpu.py --replay Mark/recordings Mark/recordings2
"""

from __future__ import annotations

import argparse
import base64
import binascii
import csv
import json
import os
import queue
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

AI_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(AI_DIR / "Mark"))
sys.path.insert(0, str(AI_DIR))

from tapnet_v10 import data as D            # noqa: E402
from tapnet_v10 import features as FEAT    # noqa: E402
from tapnet_v10 import export as X         # noqa: E402
from slide_detector import (                # noqa: E402
    FftTapDetector, FftTapParams, MIC_BYTES_PER_FRAME, MIC_SAMPLE_RATE_HZ, pcm16_to_array,
)

DEFAULT_MODEL = AI_DIR / "export_v10" / "tapnet_v10_taps"


# ----------------------------------------------------------------------------- model wrapper
class TapModel:
    """Exported model + the exact inference recipe used at runtime."""

    def __init__(self, model_path: str, threshold: float = 0.5):
        self.arrays, self.meta = X.load(model_path + ".npz", model_path + ".json")
        self.classes = list(self.meta["classes"])
        self.config = self.meta["config"]
        self.threshold = threshold
        self.window = self.meta["window"]
        trained_norm = self.meta["features"].get("mic_norm", "floor")
        if self.config.get("use_mic", True) and trained_norm != FEAT.MIC_NORM:
            raise SystemExit(f"the exported model was trained with mic normalisation "
                             f"{trained_norm!r} but tapnet_v10.features.MIC_NORM is "
                             f"{FEAT.MIC_NORM!r}; retrain or switch the constant")
        self.mic_norm = trained_norm

    def classify(self, imu_raw: np.ndarray, mic_raw: np.ndarray):
        started = time.perf_counter()
        imu_feat = FEAT.imu_features(imu_raw[None])[0]
        mic_feat = FEAT.mic_features(mic_raw[None])[0]
        features_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        probs = X.forward(imu_feat, mic_feat, self.arrays, self.config)
        forward_ms = (time.perf_counter() - started) * 1000.0
        index = int(np.argmax(probs))
        accepted = index >= D.TAP0 and float(probs[index]) >= self.threshold
        return dict(index=index, label=self.classes[index], probability=float(probs[index]),
                    accepted=accepted, probabilities=probs,
                    compute_ms=features_ms + forward_ms, features_ms=features_ms,
                    forward_ms=forward_ms)


# ----------------------------------------------------------------------------- network protocol
def send_response(conn, message):
    if conn is None:
        return
    try:
        conn.sendall((message + "\n").encode("utf-8"))
    except OSError:
        pass


def queue_client_message(row, conn, events):
    if row in (["CMD", "REMOVE_LAST"], ["REMOVE_LAST"]):
        events.put(("remove_last", conn))
        return
    if row and row[0] == "MIC":
        if len(row) != 4:
            return
        try:
            timestamp_ns = int(row[1])
            sample_rate = int(row[2])
            pcm = base64.b64decode(row[3], validate=True)
        except (ValueError, binascii.Error):
            return
        if sample_rate != MIC_SAMPLE_RATE_HZ or not pcm or len(pcm) % MIC_BYTES_PER_FRAME:
            return
        events.put(("mic", conn, (timestamp_ns, pcm)))
        return
    if len(row) != 5 or row[0] == "t_ns" or row[1] not in ("accel", "gyro", "mag"):
        return
    try:
        events.put(("sample", conn, (int(row[0]), row[1],
                                     float(row[2]), float(row[3]), float(row[4]))))
    except ValueError:
        return


def read_client(conn, address, events):
    print(f"Connected: {address}", flush=True)
    try:
        with conn.makefile("r", encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                queue_client_message(row, conn, events)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        print(f"Connection read error: {error}", flush=True)
    print(f"Disconnected: {address}", flush=True)


def receive_connections(events, host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen()
        print(f"Listening on {host}:{port} ...", flush=True)
        while True:
            conn, address = server.accept()
            with conn:
                read_client(conn, address, events)


# ----------------------------------------------------------------------------- live engine
class LiveEngine:
    """Ring buffers, the trigger, the impact search and the decision."""

    def __init__(self, model: TapModel, fft_params: FftTapParams, history_seconds=5.0,
                 cooldown_ms=260.0, log_csv=None, verbose=True, audio_offset_ms=0.0,
                 dump_dir=None):
        self.model = model
        self.fft_params = fft_params
        self.detector = FftTapDetector(fft_params)
        self.history_ns = int(history_seconds * 1e9)
        self.cooldown_ns = int(cooldown_ms * 1e6)
        self.imu_t = deque()
        self.imu_v = deque()
        self.gyro_t = deque()
        self.gyro_v = deque()
        self.mic_chunks = deque()
        self.latest_imu_ns = None
        self.latest_mic_ns = None
        self.pending = None
        self.last_decision_ns = -10 ** 18
        self.first_imu_ns = None
        self.first_mic_ns = None
        self.reported_start_offset = False
        self.counts = dict(triggers=0, accepted=0, rejected=0, by_class={})
        self.verbose = verbose
        self.debug = False
        self.audio_offset_ns = int(round(audio_offset_ms * 1e6))
        self.dump_dir = Path(dump_dir) if dump_dir else None
        if self.dump_dir:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.audio_shift_ms = 0.0
        self.audio_warnings = 0
        self.decisions = 0
        self.log_csv = log_csv
        if log_csv:
            Path(log_csv).parent.mkdir(parents=True, exist_ok=True)
            with open(log_csv, "w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(
                    ["t_wall", "t_trig_ns", "t_imp_ns", "label", "probability", "accepted",
                     "compute_ms", "data_latency_ms"] + [f"p_{c}" for c in model.classes])

    # -- ingestion
    def add_sample(self, timestamp_ns, sensor, x, y, z):
        if sensor == "accel":
            self.imu_t.append(timestamp_ns)
            self.imu_v.append((x, y, z))
            if self.first_imu_ns is None:
                self.first_imu_ns = timestamp_ns
            if self.latest_imu_ns is None or timestamp_ns > self.latest_imu_ns:
                self.latest_imu_ns = timestamp_ns
            cutoff = self.latest_imu_ns - self.history_ns
            while self.imu_t and self.imu_t[0] < cutoff:
                self.imu_t.popleft(); self.imu_v.popleft()

    def add_mic_chunk(self, timestamp_ns, pcm):
        timestamp_ns = int(timestamp_ns) - self.audio_offset_ns     # bring audio onto the sensor clock
        frames = len(pcm) // MIC_BYTES_PER_FRAME
        end_ns = timestamp_ns + round(frames * 1e9 / MIC_SAMPLE_RATE_HZ)
        self.mic_chunks.append(dict(start_ns=timestamp_ns, end_ns=end_ns, pcm=pcm))
        if self.first_mic_ns is None:
            self.first_mic_ns = timestamp_ns
        if not self.reported_start_offset and self.first_imu_ns is not None:
            self.reported_start_offset = True
            print(f"audio/sensor start offset: "
                  f"{(self.first_mic_ns - self.first_imu_ns) / 1e6:+.0f} ms "
                  f"(audio chunk 0 minus first accel sample)", flush=True)
        if self.latest_mic_ns is None or end_ns > self.latest_mic_ns:
            self.latest_mic_ns = end_ns
        cutoff = self.latest_mic_ns - self.history_ns
        while self.mic_chunks and self.mic_chunks[0]["end_ns"] < cutoff:
            self.mic_chunks.popleft()

    # -- buffers as arrays
    def _imu_arrays(self):
        if not self.imu_t:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        return np.asarray(self.imu_t, np.int64), np.asarray(self.imu_v, np.float64)

    def _mic_array(self):
        """(samples, 2) plus the timestamp of sample 0, from the *contiguous* newest run of chunks.

        A gap (a dropped chunk, or a sender that jumps its clock) ends the run: gluing audio
        across a gap would silently feed the model the wrong samples.
        """
        if not self.mic_chunks:
            return np.zeros((0, 2)), 0
        ordered = sorted(self.mic_chunks, key=lambda c: c["start_ns"])
        run = [ordered[-1]]
        for chunk in reversed(ordered[:-1]):
            if run[-1]["start_ns"] - chunk["end_ns"] > 50_000_000:      # > 50 ms gap -> stop
                break
            run.append(chunk)
        chunks = sorted(run, key=lambda c: c["start_ns"])
        first = chunks[0]["start_ns"]
        total = sum(len(c["pcm"]) // MIC_BYTES_PER_FRAME for c in chunks)
        out = np.zeros((total, 2), np.float64)
        for chunk in chunks:
            block = pcm16_to_array(chunk["pcm"], 2)
            start = int(round((chunk["start_ns"] - first) * MIC_SAMPLE_RATE_HZ / 1e9))
            count = min(len(block), total - start)
            if count > 0:
                out[start:start + count] = block[:count]
        return out, first

    # -- trigger
    def maybe_trigger(self, conn):
        """Run the FFT tap trigger on the newest accel sample; returns a pending event or None."""
        if self.pending is not None or self.latest_imu_ns is None:
            return None
        times, values = self._imu_arrays()
        if len(times) < self.fft_params.min_samples:
            return None
        window_ns = int(self.fft_params.window_seconds * 1e9)
        first = int(np.searchsorted(times, times[-1] - window_ns, side="left"))
        if len(times) - first < self.fft_params.min_samples:
            return None
        areas = FEAT_AREAS(times[first:], values[first:], self.fft_params)
        if not self.detector.push(areas):
            return None
        trigger_ns = int(times[-1])
        if trigger_ns - self.last_decision_ns < self.cooldown_ns:
            return None
        self.counts["triggers"] += 1
        self.pending = dict(trigger_ns=trigger_ns, impact_ns=None, conn=conn,
                            created=time.monotonic())
        send_response(conn, "TAP_DETECTED")
        return self.pending

    def maybe_resolve(self):
        """Advance the pending event; classify once all the data it needs has arrived."""
        if self.pending is None:
            return None
        event = self.pending
        if event["impact_ns"] is None:
            if self.latest_imu_ns < event["trigger_ns"] + 60_000_000:
                return None
            times, values = self._imu_arrays()
            impact, strength = D.find_impact(times, values,
                                             event["trigger_ns"] - 300_000_000,
                                             event["trigger_ns"] + 60_000_000)
            if impact is None:
                self.pending = None
                return None
            event["impact_ns"] = impact
            event["strength"] = strength

        needed = event["impact_ns"] + int(D.MIC_POST_MS * 1e6)
        if self.latest_imu_ns < event["impact_ns"] + int(D.IMU_POST_MS * 1e6):
            return None
        if self.latest_mic_ns is None or self.latest_mic_ns < needed:
            return None

        accel_t, accel_ms2 = self._imu_arrays()
        gyro_t, gyro_rs = self.gyro_arrays()
        mic, mic_start = self._mic_array()
        imu_window = D.build_windows(
            event["impact_ns"], accel_t, accel_ms2 / 9.80665, gyro_t, gyro_rs,
            0, np.zeros((0, 2)), MIC_SAMPLE_RATE_HZ)[0]

        # ---- place the audio window on the sensor clock; never silently feed a constant window
        window_ns = int(D.MIC_POST_MS * 1e6)
        mic_t0 = int(event["impact_ns"])
        self.audio_shift_ms = 0.0
        if len(mic):
            audio_first = int(mic_start)
            audio_last = audio_first + int(round(len(mic) * 1e9 / MIC_SAMPLE_RATE_HZ))
            overlap = (min(event["impact_ns"] + window_ns, audio_last)
                       - max(event["impact_ns"], audio_first)) / window_ns
            if overlap < 0.5:
                # the audio timeline and the sensor timeline disagree: keep the window inside the
                # audio (real sound, possibly at the wrong time) instead of feeding a constant
                mic_t0 = max(min(event["impact_ns"], audio_last - window_ns), audio_first)
                self.audio_shift_ms = (mic_t0 - event["impact_ns"]) / 1e6
                self.audio_warnings += 1
                if self.audio_warnings <= 3 or self.audio_warnings % 50 == 0:
                    print(f"WARNING: the audio timeline does not match the sensors (window overlaps "
                          f"only {overlap * 100:.0f}% of the audio buffer). Moved the audio window "
                          f"by {self.audio_shift_ms:+.0f} ms. "
                          f"Suggested: --audio-offset-ms "
                          f"{self.audio_offset_ns / 1e6 + self.audio_shift_ms:+.0f}", flush=True)
        mic_window = D.slice_mic(event["impact_ns"], mic_t0, mic, MIC_SAMPLE_RATE_HZ)

        mic_rms = float(np.sqrt((mic_window ** 2).mean())) if len(mic_window) else 0.0
        if self.debug:
            print(f"  [debug] trig {event['trigger_ns']} impact {event['impact_ns']} "
                  f"mic_t0 {mic_t0} shift {self.audio_shift_ms:+.0f} ms n_mic {len(mic)} "
                  f"mic_rms {mic_rms:.1f} imu[0] {imu_window[0].round(2)} "
                  f"mic[0] {mic_window[0]} mic[3000] {mic_window[3000]}", flush=True)
        if mic_rms < 1.0:
            print(f"WARNING: the microphone window is silent (rms {mic_rms:.2f}); the model is "
                  f"answering from the IMU alone, which is NOT how it was trained.",
                  flush=True)
        result = self.model.classify(imu_window, mic_window)
        decision_ns = event["impact_ns"] + int(D.MIC_POST_MS * 1e6)
        latency_ms = (decision_ns - event["trigger_ns"]) / 1e6
        self.last_decision_ns = event["impact_ns"]
        self.pending = None
        self.counts["accepted" if result["accepted"] else "rejected"] += 1
        self.counts["by_class"][result["label"]] = \
            self.counts["by_class"].get(result["label"], 0) + 1

        verdict = result["label"].upper() if result["accepted"] else f"{result['label']} (rejected)"
        if self.verbose:
            bars = " ".join(f"{c}:{p:.2f}" for c, p in zip(self.model.classes, result["probabilities"]))
            print(f"{time.strftime('%H:%M:%S')}  {verdict:<18} p={result['probability']:.3f}  "
                  f"compute {result['compute_ms']:.1f} ms  data-latency {latency_ms:.0f} ms  | {bars}",
                  flush=True)
        if self.log_csv:
            with open(self.log_csv, "a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(
                    [time.strftime("%Y-%m-%dT%H:%M:%S"), event["trigger_ns"], event["impact_ns"],
                     result["label"], round(result["probability"], 4), int(result["accepted"]),
                     round(result["compute_ms"], 2), round(latency_ms, 1)]
                    + [round(float(p), 4) for p in result["probabilities"]])
        if self.dump_dir is not None:
            self.decisions += 1
            np.savez(self.dump_dir / f"{self.decisions:04d}.npz",
                     imu=imu_window, mic=mic_window,
                     probs=result["probabilities"], label=result["label"],
                     trigger_ns=event["trigger_ns"], impact_ns=event["impact_ns"],
                     mic_t0_ns=mic_t0, audio_shift_ms=self.audio_shift_ms,
                     mic_rms=mic_rms, ok=np.array([mic_rms >= 1.0]))
        send_response(event["conn"], "SAMPLE_SAVED")
        return result

    def _mic_clock_skew_ns(self, accel_t):
        """Offset between the newest mic timestamp and the newest accel timestamp."""
        if self.latest_mic_ns is None or len(accel_t) == 0:
            return 0
        return abs(int(self.latest_mic_ns) - int(accel_t[-1]))

    def gyro_arrays(self):
        if not self.gyro_t:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        return np.asarray(self.gyro_t, np.int64), np.asarray(self.gyro_v, np.float64)


def FEAT_AREAS(times, values, params):
    from slide_detector import fft_tap_areas
    return fft_tap_areas(times, values[:, 0], values[:, 1], values[:, 2], params)


# ----------------------------------------------------------------------------- replay
def replay(paths, model: TapModel, limit=0, split_name="all"):
    """Evaluate the exported model on real dumps, with the training window recipe.

    `split_name="test"` restricts the replay to the held-out test files of the cache split, which
    is the only honest number; "all" includes the files the model trained on.
    """
    pairs, _dropped = D.scan(paths, verbose=False)
    if split_name == "test":
        cache_path = AI_DIR / "cache_v10" / "taps.npz"
        if cache_path.is_file():
            cache = D.load_cache(str(cache_path))
            split = D.make_split(cache, seed=69)
            names = {str(cache["arrays"]["name"][i]) for i in split["test"]}
            pairs = [p for p in pairs if p.name in names]
        else:
            print("  (no cache, replaying everything)")
    if limit:
        pairs = pairs[:limit]
    truth, predictions, probabilities = [], [], []
    compute = []
    confusion = np.zeros((len(model.classes), len(model.classes)), np.int64)
    for index, pair in enumerate(pairs):
        imu, mic = D.extract_windows(pair)
        result = model.classify(imu, mic)
        truth.append(pair.y); predictions.append(result["index"])
        probabilities.append(result["probabilities"]); compute.append(result["compute_ms"])
        confusion[pair.y, result["index"]] += 1
        if (index + 1) % 200 == 0:
            print(f"  {index + 1}/{len(pairs)}", flush=True)

    truth = np.asarray(truth); predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)
    tap = truth >= D.TAP0
    accuracy = float((predictions == truth).mean())
    tap_accuracy = float((predictions[tap] == truth[tap]).mean())
    reject_accuracy = float((predictions[~tap] == 0).mean()) if (~tap).any() else float("nan")
    recall = [float((predictions[truth == c] == c).mean()) for c in range(len(model.classes))
              if (truth == c).any()]

    print()
    print("=" * 88)
    print(f"REPLAY on {len(pairs)} dumps: accuracy {accuracy:.4f} | tap {tap_accuracy:.4f} | "
          f"none {reject_accuracy:.4f} | balanced {np.mean(recall):.4f}")
    print(f"  compute: median {np.median(compute):.2f} ms, p95 {np.percentile(compute, 95):.2f} ms")
    print("  per class:")
    for index, name in enumerate(model.classes):
        support = int((truth == index).sum())
        got = int((predictions[truth == index] == index).sum())
        print(f"    {name:<8} recall {got / support if support else float('nan'):.3f}  ({got}/{support})")
    print("  confusion (rows = truth, columns = prediction):")
    header = "        " + "".join(f"{c[:6]:>8}" for c in model.classes)
    print(header)
    for index, name in enumerate(model.classes):
        print(f"    {name:<6}" + "".join(f"{value:>8d}" for value in confusion[index]))

    print("\n  operating table (tap_hit = correct class and p >= thr; none_FA = reject accepted):")
    print(f"    {'thr':>5}{'tap_hit':>9}{'none_FA':>9}{'coverage':>9}")
    maxp = probabilities.max(1)
    predicted = probabilities.argmax(1)
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        accepted = (predicted >= D.TAP0) & (maxp >= threshold)
        hit = accepted[tap] & (predicted[tap] == truth[tap])
        false_accept = accepted[~tap]
        print(f"    {threshold:>5.2f}{hit.mean():>9.3f}"
              f"{(false_accept.mean() if (~tap).any() else float('nan')):>9.3f}"
              f"{accepted.mean():>9.3f}")
    print("=" * 88)
    return dict(accuracy=accuracy, tap_accuracy=tap_accuracy, reject_accuracy=reject_accuracy,
                confusion=confusion.tolist(), compute_median=float(np.median(compute)))


# ----------------------------------------------------------------------------- main loop
def run_live(model, args):
    events = queue.Queue()
    engine = LiveEngine(model, FftTapParams(area_sum_threshold=args.fft_area,
                                            area_ratio_threshold_percent=args.fft_ratio),
                        log_csv=args.log_csv, verbose=not args.quiet,
                        audio_offset_ms=args.audio_offset_ms, dump_dir=args.dump_window)
    engine.debug = args.debug
    receiver = threading.Thread(target=receive_connections, args=(events, args.host, args.port),
                                daemon=True)
    receiver.start()
    print(f"model      : {args.model}.npz ({model.meta['params'] / 1e3:.0f}k params, "
          f"{model.meta['macs'] / 1e6:.2f}M MACs)")
    print(f"classes    : {model.classes}  (threshold {args.threshold})")
    print(f"window     : IMU {D.IMU_PRE_MS:g} ms before .. {D.IMU_POST_MS:g} ms after the impact, "
          f"mic {D.MIC_POST_MS:g} ms after the impact")
    print(f"trigger    : FFT area > {args.fft_area:g} and ratio > {args.fft_ratio:g}%")
    print(f"mic norm   : {model.mic_norm} (per channel, within the window)")
    print(f"audio      : offset {args.audio_offset_ms:+.0f} ms"
          + (f", windows dumped to {args.dump_window}" if args.dump_window else ""))
    print("waiting for the phone ...", flush=True)

    running = True
    try:
        while running:
            try:
                kind, conn, payload = events.get(timeout=0.05)
            except queue.Empty:
                kind = None
            if kind == "remove_last":
                send_response(conn, "NO_SAMPLE_TO_REMOVE")
            elif kind == "mic":
                engine.add_mic_chunk(*payload)
            elif kind == "sample":
                timestamp_ns, sensor, x, y, z = payload
                if sensor == "gyro":
                    engine.gyro_t.append(timestamp_ns)
                    engine.gyro_v.append((x, y, z))
                    cutoff = timestamp_ns - engine.history_ns
                    while engine.gyro_t and engine.gyro_t[0] < cutoff:
                        engine.gyro_t.popleft(); engine.gyro_v.popleft()
                else:
                    engine.add_sample(timestamp_ns, sensor, x, y, z)
                    if sensor == "accel":
                        engine.maybe_trigger(conn)
            if engine.pending is not None:
                engine.maybe_resolve()
    except KeyboardInterrupt:
        print("\nstopping.")
    print(f"triggers {engine.counts['triggers']}, accepted {engine.counts['accepted']}, "
          f"rejected {engine.counts['rejected']}, by class {engine.counts['by_class']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(DEFAULT_MODEL),
                        help="exported model without the extension (.npz + .json)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="minimum probability to accept a tap")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--fft-area", type=float, default=15.0, help="FFT tap trigger area threshold")
    parser.add_argument("--fft-ratio", type=float, default=15.0, help="FFT tap trigger ratio (%%)")
    parser.add_argument("--log-csv", default=None, help="append every decision to this CSV")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--debug", action="store_true", help="print the window the model received")
    parser.add_argument("--audio-offset-ms", type=float, default=0.0,
                        help="shift the incoming microphone timestamps onto the sensor clock "
                             "(use the value the warning suggests)")
    parser.add_argument("--dump-window", default=None,
                        help="save every classified window (imu, mic, probabilities) to this folder")
    parser.add_argument("--replay", nargs="*", default=None,
                        help="evaluate on recorded dumps instead of listening")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--replay-split", default="all", choices=["all", "test"],
                        help="'test' = only the held-out test files (the honest number)")
    args = parser.parse_args()

    if not Path(args.model + ".npz").is_file():
        raise SystemExit(f"model not found: {args.model}.npz (train first, or pass --model)")
    model = TapModel(args.model, threshold=args.threshold)
    if args.replay is not None:
        root = AI_DIR
        paths = [str(Path(p) if Path(p).is_absolute() else root / p) for p in args.replay] or \
                [str(root / "Mark" / "recordings"), str(root / "Mark" / "recordings2")]
        replay(paths, model, limit=args.limit, split_name=args.replay_split)
        return
    run_live(model, args)


if __name__ == "__main__":
    main()
