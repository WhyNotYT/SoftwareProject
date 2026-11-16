#!/usr/bin/env python3
"""Audit `Mark/recordings` (Phase 1, deliverable 1.4).

Prints, for the data collected with `server_fft_microphone_stereo_slide.py` (and for the older
dumps that have no sidecar yet):

  * counts per class, per session and per phone,
  * counts per mode folder (so `slide_left` / `slide_right` … stay visible),
  * missing pairs (CSV without WAV, WAV without CSV, sidecar without pair),
  * microphone coverage and IMU rate from the sidecars,
  * duration histograms of the microphone and IMU windows,
  * the slide detector's `rejected_short` / `rejected_long` totals,
  * an acceptance table against the Phase-1 request (Plan_tapnet_v10_1.md §6).

Also usable as a library: `audit(root)` returns the same data as a dict.

Usage
-----
    cd AI
    .venv/bin/python Mark/tools/check_dataset.py
    .venv/bin/python Mark/tools/check_dataset.py Mark/recordings --json out.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

MARK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MARK_DIR))

# Class of each mode folder (mirrors server_fft_microphone_stereo_slide.mode_class)
TAP_MODES = ("left", "right", "up", "down", "front")
SLIDE_MODES = ("slide_left", "slide_right", "slide_up", "slide_down", "slide_front")
MODE_ALIASES = {"top": "up", "bottom": "down"}
STREAM_SCENES = ("idle_hand", "walking", "speech_tv", "wear_on_off", "table_noise")

# Acceptance targets from Plan_tapnet_v10_1.md §6 (min, target)
TARGETS = {
    "left": (100, 150), "right": (100, 150), "up": (100, 150), "down": (100, 150),
    "front": (100, 150), "slide": (100, 150),
    "second_phone_per_class": (30, 50),
    "stream_minutes": (8.0, 15.0),
}


def mode_class(mode):
    mode = MODE_ALIASES.get(mode, mode)
    if mode in TAP_MODES:
        return mode
    if mode in SLIDE_MODES:
        return "slide"
    if mode.startswith("stream_"):
        return "stream"
    if mode.endswith("_reject") or mode.startswith("reject_"):
        return "reject"
    return mode


def read_wav_duration(path):
    try:
        with wave.open(str(path), "rb") as handle:
            frames, rate = handle.getnframes(), handle.getframerate()
        return frames / rate if rate else 0.0
    except (wave.Error, OSError):
        return None


def read_csv_stats(path):
    """(rows, first_t_ns, last_t_ns, accel_count, rate_hz) for a motion CSV."""
    first = last = None
    rows = accel = 0
    times = []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if len(row) < 2 or row[0] == "t_ns":
                    continue
                try:
                    timestamp = int(row[0])
                except ValueError:
                    continue
                rows += 1
                first = timestamp if first is None else min(first, timestamp)
                last = timestamp if last is None else max(last, timestamp)
                if row[1] == "accel":
                    accel += 1
                    times.append(timestamp)
    except OSError:
        return None
    rate = None
    if len(times) > 3:
        intervals = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
        if intervals:
            rate = 1e9 / intervals[len(intervals) // 2]
    return dict(rows=rows, first_ns=first, last_ns=last, accel=accel, rate_hz=rate,
                duration_s=((last - first) / 1e9 if first is not None else 0.0))


def load_sidecar(path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def histogram(values, edges):
    counts = [0] * (len(edges) - 1)
    for value in values:
        for index in range(len(edges) - 1):
            if edges[index] <= value < edges[index + 1]:
                counts[index] += 1
                break
        else:
            if value >= edges[-1]:
                counts[-1] += 1
    return counts


def audit(root: Path, verbose=True):
    plot_dirs = sorted([p for p in root.iterdir() if p.is_dir()]) if root.is_dir() else []
    items = []
    problems = []
    for plot_dir in plot_dirs:
        motion_root = plot_dir / "motion_sensors"
        mic_root = plot_dir / "mic"
        modes = set()
        if motion_root.is_dir():
            modes |= {p.name for p in motion_root.iterdir() if p.is_dir()}
        if mic_root.is_dir():
            modes |= {p.name for p in mic_root.iterdir() if p.is_dir()}
        for mode in sorted(modes):
            motion_dir = motion_root / mode
            mic_dir = mic_root / mode
            csv_ids = {p.stem for p in motion_dir.glob("*.csv")} if motion_dir.is_dir() else set()
            json_ids = {p.stem for p in motion_dir.glob("*.json")} if motion_dir.is_dir() else set()
            wav_ids = {p.stem for p in mic_dir.glob("*.wav")} if mic_dir.is_dir() else set()
            for stem in sorted(csv_ids - wav_ids):
                problems.append(f"missing WAV for {plot_dir.name}/motion_sensors/{mode}/{stem}.csv")
            for stem in sorted(wav_ids - csv_ids):
                problems.append(f"missing CSV for {plot_dir.name}/mic/{mode}/{stem}.wav")
            for stem in sorted(json_ids - csv_ids):
                problems.append(f"sidecar without CSV: {plot_dir.name}/motion_sensors/{mode}/{stem}.json")
            for stem in sorted(csv_ids & wav_ids):
                csv_path = motion_dir / f"{stem}.csv"
                wav_path = mic_dir / f"{stem}.wav"
                json_path = motion_dir / f"{stem}.json"
                sidecar = load_sidecar(json_path) if json_path.exists() else None
                stats = read_csv_stats(csv_path) or {}
                mic_duration = read_wav_duration(wav_path)
                items.append(dict(
                    plot=plot_dir.name, mode=mode, class_name=mode_class(mode), stem=stem,
                    csv=str(csv_path), wav=str(wav_path),
                    sidecar=sidecar,
                    session=(sidecar or {}).get("session"),
                    phone=(sidecar or {}).get("phone"),
                    trigger=(sidecar or {}).get("trigger"),
                    mic_duration_s=mic_duration,
                    mic_coverage=(sidecar or {}).get("mic_coverage"),
                    imu_rows=stats.get("rows"),
                    imu_duration_s=stats.get("duration_s"),
                    imu_rate_hz=(sidecar or {}).get("imu_rate_hz") or stats.get("rate_hz"),
                    rejected_short=(sidecar or {}).get("slide_event", {}).get("rejected_short"),
                ))

    if verbose:
        print_audit(root, items, problems)
    return dict(root=str(root), items=items, problems=problems,
                summary=summarise(items, problems))


def summarise(items, problems):
    per_class = Counter(item["class_name"] for item in items)
    per_mode = Counter(item["mode"] for item in items)
    per_session = Counter((item["class_name"], item["session"] or "unknown") for item in items)
    per_phone = Counter((item["class_name"], item["phone"] or "unknown") for item in items)
    stream_seconds = sum(item["mic_duration_s"] or 0.0 for item in items
                         if item["class_name"] == "stream")
    coverages = [item["mic_coverage"] for item in items if isinstance(item["mic_coverage"], (int, float))]
    rates = [item["imu_rate_hz"] for item in items if isinstance(item["imu_rate_hz"], (int, float))]
    return dict(per_class=dict(per_class), per_mode=dict(per_mode),
                per_session={f"{c}/{s}": n for (c, s), n in sorted(per_session.items())},
                per_phone={f"{c}/{p}": n for (c, p), n in sorted(per_phone.items())},
                stream_minutes=stream_seconds / 60.0,
                mic_coverage_median=(sorted(coverages)[len(coverages) // 2] if coverages else None),
                mic_coverage_below_99=sum(1 for c in coverages if c < 0.99),
                imu_rate_median=(sorted(rates)[len(rates) // 2] if rates else None),
                sidecars=sum(1 for item in items if item["sidecar"]),
                items=len(items), problems=len(problems))


def print_acceptance(summary, items):
    per_class = summary["per_class"]
    print()
    print("=" * 92)
    print("ACCEPTANCE vs Plan_tapnet_v10_1.md §6")
    print("=" * 92)
    print(f"{'data':<26} {'min':>6} {'target':>7} {'have':>7}   status")
    print("-" * 92)
    all_green = True
    for name in ("left", "right", "up", "down", "front", "slide"):
        have = per_class.get(name, 0)
        minimum, target = TARGETS[name]
        status = "OK" if have >= target else ("min met" if have >= minimum else "MISSING")
        all_green &= have >= minimum
        print(f"{name + ' recordings':<26} {minimum:>6} {target:>7} {have:>7}   {status}")
    for name in ("reject", "stream"):
        if per_class.get(name):
            print(f"{name + ' recordings':<26} {'-':>6} {'-':>7} {per_class[name]:>7}   (negatives)")
    stream_minutes = summary["stream_minutes"]
    minimum, target = TARGETS["stream_minutes"]
    status = "OK" if stream_minutes >= target else ("min met" if stream_minutes >= minimum else "MISSING")
    all_green &= stream_minutes >= minimum
    print(f"{'stream minutes':<26} {minimum:>6.1f} {target:>7.1f} {stream_minutes:>7.1f}   {status}")

    sessions_per_class = defaultdict(set)
    for item in items:
        sessions_per_class[item["class_name"]].add(item["session"] or "unknown")
    print()
    print("sessions per class (target: >= 3, so the CV can hold out a whole session):")
    for name in ("left", "right", "up", "down", "front", "slide"):
        sessions = sessions_per_class.get(name, set())
        flag = "" if len(sessions) >= 3 else "   <- needs more sessions"
        print(f"  {name:<8} {len(sessions):>2} {sorted(sessions)}{flag}")

    phones = {item["phone"] or "unknown" for item in items}
    print(f"\nphones seen: {sorted(phones)}")
    if len(phones) < 2:
        print("  only one phone so far -> the cross-device test (second phone, 30/50 per class) "
              "cannot run yet")
    return all_green


def print_audit(root, items, problems):
    summary = summarise(items, problems)
    print("=" * 92)
    print(f"dataset audit: {root}")
    print("=" * 92)
    print(f"paired recordings : {summary['items']}")
    print(f"with sidecar      : {summary['sidecars']}  (the rest are older dumps without one)")
    print(f"per class         : {summary['per_class']}")
    print(f"per mode folder   : {summary['per_mode']}")
    print()
    print("per class / session:")
    for key, count in summary["per_session"].items():
        print(f"  {key:<28} {count:>5}")
    print("per class / phone:")
    for key, count in summary["per_phone"].items():
        print(f"  {key:<28} {count:>5}")

    coverages = [item["mic_coverage"] for item in items if isinstance(item["mic_coverage"], (int, float))]
    if coverages:
        print()
        print(f"microphone coverage: median {summary['mic_coverage_median'] * 100:.2f}%, "
              f"{summary['mic_coverage_below_99']}/{len(coverages)} below 99%")
    rates = [item["imu_rate_hz"] for item in items if isinstance(item["imu_rate_hz"], (int, float))]
    if rates:
        print(f"IMU rate           : median {summary['imu_rate_median']:.1f} Hz "
              f"(min {min(rates):.0f}, max {max(rates):.0f})")

    mic_durations = [item["mic_duration_s"] for item in items if item["mic_duration_s"]]
    imu_durations = [item["imu_duration_s"] for item in items if item["imu_duration_s"]]
    print()
    print("microphone window duration histogram (s):")
    edges = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 10.0]
    for edge, count in zip(edges, histogram(mic_durations, edges)):
        if count:
            print(f"  {edge:>5.2f}-: {count:>5}  {'#' * min(60, count)}")
    print("IMU window duration histogram (s):")
    for edge, count in zip(edges, histogram(imu_durations, edges)):
        if count:
            print(f"  {edge:>5.2f}-: {count:>5}  {'#' * min(60, count)}")

    rejected_short = sum(item["rejected_short"] or 0 for item in items if item["rejected_short"])
    if rejected_short:
        print(f"\nslide rejected_short recorded in sidecars: {rejected_short}")

    if problems:
        print()
        print(f"problems ({len(problems)}):")
        for line in problems[:25]:
            print(f"  ! {line}")
        if len(problems) > 25:
            print(f"  ... +{len(problems) - 25} more")
    else:
        print("\nno missing pairs or orphan files.")

    print_acceptance(summary, items)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", default=str(MARK_DIR / "recordings"))
    parser.add_argument("--json", default=None, help="write the full audit as JSON")
    args = parser.parse_args()

    result = audit(Path(args.root))
    if args.json:
        payload = dict(root=result["root"], summary=result["summary"],
                       problems=result["problems"],
                       items=[{k: v for k, v in item.items() if k not in ("sidecar",)}
                              for item in result["items"]])
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, default=str)
        print(f"\nJSON written to {args.json}")


if __name__ == "__main__":
    main()
