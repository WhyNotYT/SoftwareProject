#!/usr/bin/env python3
"""Offline replay and tuning of the slide detector (Phase 1, deliverable 1.2).

Replays the *server's own* detector (`Mark/slide_detector.py`, imported — not re-implemented) on

  * the legacy `Mark/SlideExamples/tap_slide_*.{csv,wav}` pairs (192 kHz stereo, countdown markers),
    resampled to 16 kHz with a factor-12 anti-alias polyphase filter and with the first 0.4 s cut,
  * the server's new dumps `recordings/<plot>/mic/<mode>/NNNN.wav` (16 kHz), to check that taps do
    **not** fire the slide detector,

and also replays the **old** FFT-area tap detector on the same files so the two triggers can be
compared on identical data (the plan's "1–8 dumps per slide" problem).

Outputs a per-file table, a summary, and a threshold sweep (`R_HI × MIN_DUR × HANG`) that is written
to a text file next to the log.  Nothing is claimed beyond a sanity check: there are 9 legacy pairs
from one 2018 session, recorded at 192 kHz through a different capture path.

Usage
-----
    cd AI
    .venv/bin/python Mark/tools/calibrate_slide_detector.py
    .venv/bin/python Mark/tools/calibrate_slide_detector.py --sweep
    .venv/bin/python Mark/tools/calibrate_slide_detector.py --recordings Mark/recordings --limit 50
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

MARK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MARK_DIR))

from slide_detector import (          # noqa: E402
    FftTapParams,
    SlideDetectorParams,
    load_wav_stereo,
    replay_fft_tap_detector,
    replay_slide_detector,
    resample_to_16k,
)

LEGACY_CUT_SECONDS = 0.4       # audio-start artefact seen in the legacy examples
ON_TAP_TOLERANCE_S = 0.5       # "found the slide" = within +-0.5 s of marker 0


# ----------------------------------------------------------------------------- legacy loading
def read_legacy_csv(path):
    """Return (audio_start_ns, marker_ns dict, accel (t,x,y,z) array) from a legacy CSV."""
    audio_start_ns = None
    markers = {}
    accel_t, accel_v = [], []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 2:
                continue
            sensor = row[1]
            if sensor == "audio_start":
                audio_start_ns = int(row[0])
            elif sensor == "marker":
                markers[int(float(row[2]))] = int(row[0])
            elif sensor == "accel":
                accel_t.append(int(row[0]))
                accel_v.append((float(row[2]), float(row[3]), float(row[4])))
    return audio_start_ns, markers, (np.asarray(accel_t), np.asarray(accel_v))


def legacy_slide_files(examples_dir):
    """All `tap_slide_N.wav` with their CSV when present (pairs and orphans are both reported)."""
    files = []
    for wav_path in sorted(glob.glob(str(examples_dir / "tap_slide_*.wav"))):
        stem = Path(wav_path).stem
        csv_path = Path(wav_path).with_suffix(".csv")
        files.append((stem, Path(wav_path), csv_path if csv_path.exists() else None))
    return files


def load_legacy_audio(wav_path):
    """192 kHz stereo -> 16 kHz, first 0.4 s removed (plan §3.1)."""
    audio, rate = load_wav_stereo(wav_path)
    audio = resample_to_16k(audio, rate)
    cut = int(round(LEGACY_CUT_SECONDS * 16000))
    return audio[cut:]


# ----------------------------------------------------------------------------- replay helpers
def analyse_legacy(stem, wav_path, csv_path, params):
    """Replay both triggers on one legacy slide and return a result record."""
    audio = load_legacy_audio(wav_path)
    events, detector = replay_slide_detector(audio, 16000, params, close_at_end=True)

    marker0_s = None
    fft_hits = []
    audio_start_ns = None
    accel_t = None
    if csv_path is not None:
        audio_start_ns, markers, (accel_t, accel_v) = read_legacy_csv(csv_path)
        if 0 in markers and audio_start_ns is not None:
            marker0_s = (markers[0] - audio_start_ns) / 1e9 - LEGACY_CUT_SECONDS
        if len(accel_t) > 100:
            fft_hits = replay_fft_tap_detector(accel_t, accel_v, FftTapParams())

    near = []
    extra = []
    for event in events:
        onset_s = event.onset_ns / 1e9
        (near if marker0_s is not None and abs(onset_s - marker0_s) <= ON_TAP_TOLERANCE_S
         else extra).append(event)

    return dict(
        stem=stem,
        wav=str(wav_path),
        has_csv=csv_path is not None,
        marker0_s=marker0_s,
        events=events,
        near=near,
        extra=extra,
        rejected_short=detector.rejected_short,
        rejected_long=detector.rejected_long,
        active_at_eof=detector.state == "ACTIVE",
        fft_hits=fft_hits,
        audio_start_ns=audio_start_ns,
        accel_t=accel_t,
    )


# A dump is 0.4 s, shorter than the 0.5 s the floor tracker needs to be warm, so an event that
# starts in the first frames of a dump is an artefact of the short file, not a live detection.
WARMUP_S = 0.08


def analyse_dump(path, params):
    """Replay the slide detector on one new-format dump (16 kHz mic)."""
    audio, rate = load_wav_stereo(path)
    audio = resample_to_16k(audio, rate)
    events_start, det_start = replay_slide_detector(audio, 16000, params, close_at_end=True)
    events_end, det_end = replay_slide_detector(audio, 16000, params, close_at_end=False)
    onsets = [e.onset_ns / 1e9 for e in events_start]
    warmup_only = bool(onsets) and max(onsets) < WARMUP_S
    return dict(path=str(path), duration_s=len(audio) / rate,
                events_start=[(e.onset_ns / 1e9, e.duration_s, e.truncated) for e in events_start],
                events_noflush=[(e.onset_ns / 1e9, e.duration_s, e.truncated) for e in events_end],
                warmup_only=warmup_only,
                rejected_short=det_start.rejected_short,
                rejected_long=det_start.rejected_long)


# ----------------------------------------------------------------------------- reporting
def print_legacy_table(results):
    print()
    print("=" * 108)
    print("LEGACY SLIDE EXAMPLES (192 kHz -> 16 kHz, first 0.4 s cut, marker 0 = slide cue)")
    print("=" * 108)
    header = (f"{'file':<16} {'csv':<4} {'m0 s':>6} {'events':>6} {'onset s':>8} {'dur s':>6} "
              f"{'d(m0) s':>7} {'trunc':>5} {'rejS':>5} {'rejL':>5} {'oldFFT':>6}")
    print(header)
    print("-" * len(header))
    for result in results:
        marker = result["marker0_s"]
        marker_text = f"{marker:>6.2f}" if marker is not None else f"{'n/a':>6}"
        first = (f"{result['stem']:<16} {'yes' if result['has_csv'] else 'no':<4} {marker_text} "
                 f"{len(result['events']):>6} ")
        tail = (f"{result['rejected_short']:>5} {result['rejected_long']:>5} "
                f"{len(result['fft_hits']):>6}")
        if not result["events"]:
            print(first + f"{'-':>8} {'-':>6} {'-':>7} {'-':>5} " + tail)
            continue
        for index, event in enumerate(result["events"]):
            onset = event.onset_ns / 1e9
            distance = (onset - marker) if marker is not None else float("nan")
            if index == 0:
                print(first
                      + f"{onset:>8.2f} {event.duration_s:>6.2f} {distance:>7.2f} "
                      + f"{'yes' if event.truncated else '':>5} " + tail)
            else:
                print(f"{'':<16} {'':<4} {'':>6} {'':>6} "
                      + f"{onset:>8.2f} {event.duration_s:>6.2f} {distance:>7.2f} "
                      + f"{'yes' if event.truncated else '':>5}")


def summary_legacy(results):
    measurable = [r for r in results if r["marker0_s"] is not None]
    found_near = [r for r in measurable if r["near"]]
    found_any = [r for r in results if r["events"]]
    fragments = sum(max(0, len(r["near"]) - 1) for r in measurable)
    extra = sum(len(r["extra"]) for r in results)
    truncated = sum(1 for r in results for e in r["events"] if e.truncated)
    rej_short = sum(r["rejected_short"] for r in results)
    rej_long = sum(r["rejected_long"] for r in results)
    fft_hits = sum(len(r["fft_hits"]) for r in results)
    fft_per_file = [len(r["fft_hits"]) for r in results if r["has_csv"]]

    print()
    print("-" * 108)
    print(f"files replayed                     : {len(results)} "
          f"({len(measurable)} with a marker-0 timestamp)")
    print(f"slide found within +-{ON_TAP_TOLERANCE_S:g} s of marker 0 : "
          f"{len(found_near)}/{len(measurable)} measurable files")
    print(f"slide found anywhere (any event)   : {len(found_any)}/{len(results)} files")
    print(f"events per slide (fragments)       : "
          f"{'exactly 1' if fragments == 0 else f'{fragments} extra event(s) inside the slide'}")
    print(f"extra events outside the slide     : {extra} "
          f"(listed above; the legacy clips contain the spoken countdown)")
    print(f"events still ACTIVE at end of clip : {truncated} (marked 'trunc'; the clip ends before "
          f"the ring-down, a live stream would close them)")
    print(f"slide detector rejected short/long : {rej_short} / {rej_long} "
          f"(taps, clicks, bumps / talking, music)")
    print(f"old FFT tap detector on the same   : {fft_hits} triggers over "
          f"{len(fft_per_file)} files "
          f"(median {np.median(fft_per_file) if fft_per_file else float('nan'):.1f}, "
          f"range {min(fft_per_file) if fft_per_file else 0}-{max(fft_per_file) if fft_per_file else 0})")
    print()
    print("KNOWN LIMITATION: 9 legacy pairs, one 2018 session, 192 kHz source through a different")
    print("capture path.  These numbers are a sanity check, NOT a performance claim.  The real")
    print("tuning input is the pilot recorded with this server at 16 kHz.")
    return dict(files=len(results), measurable=len(measurable), near=len(found_near),
                found_any=len(found_any), fragments=fragments, extra=extra,
                truncated=truncated, rejected_short=rej_short, rejected_long=rej_long,
                fft_hits=fft_hits)


def print_dump_table(dumps, title):
    print()
    print("=" * 108)
    print(title)
    print("=" * 108)
    if not dumps:
        print("  (no files)")
        return
    print(f"{'file':<44} {'dur s':>6} {'events':>6} {'rejS':>5} {'rejL':>5}  onsets")
    print("-" * 108)
    for item in dumps:
        onsets = ", ".join(f"{o:.2f}s/{d:.2f}s{'(trunc)' if t else ''}"
                           for o, d, t in item["events_start"])
        print(f"{Path(item['path']).parent.name + '/' + Path(item['path']).name:<44} "
              f"{item['duration_s']:>6.2f} {len(item['events_start']):>6} "
              f"{item['rejected_short']:>5} {item['rejected_long']:>5}  {onsets}")
    fired = sum(1 for item in dumps if item["events_start"])
    warmup = sum(1 for item in dumps if item.get("warmup_only"))
    genuine = fired - warmup
    print("-" * 108)
    print(f"slide detector produced an event on {fired}/{len(dumps)} dumps "
          f"({100.0 * fired / max(len(dumps), 1):.1f}%)")
    print(f"  of those, {warmup} only fired inside the first {WARMUP_S * 1000:.0f} ms "
          f"(the dump is 0.4 s, shorter than the 0.5 s the noise floor needs to warm up)")
    print(f"  => {genuine} dump(s) contain a real slide-length noise burst "
          f"({100.0 * genuine / max(len(dumps), 1):.2f}% false-fire rate on tap dumps)")
    if genuine:
        for item in dumps:
            if item["events_start"] and not item.get("warmup_only"):
                print(f"     genuine: {item['path']}  {item['events_start']}")

    # per-source-folder rates (taps must be 0, reject folders are the hard negatives)
    per_class = {}
    for item in dumps:
        folder = Path(item["path"]).parent.name
        entry = per_class.setdefault(folder, [0, 0])
        entry[0] += 1
        entry[1] += 1 if (item["events_start"] and not item.get("warmup_only")) else 0
    print()
    print("per folder (genuine slide events / dumps):")
    for folder in sorted(per_class):
        total, fired = per_class[folder]
        flag = "" if fired == 0 else "   <- investigate"
        print(f"  {folder:<18} {fired:>3}/{total:<5} ({100.0 * fired / total:5.1f}%){flag}")


def print_sweep(sweep_rows, baseline):
    print()
    print("=" * 108)
    print("SWEEP on the legacy examples: which (R_HI, MIN_DUR, HANG) finds the slides and stays quiet")
    print("=" * 108)
    header = f"{'R_HI':>5} {'MIN_DUR':>8} {'HANG':>6} {'near_m0':>8} {'found':>6} {'frag':>5} {'extra':>6}"
    print(header)
    print("-" * len(header))
    rows = sorted(sweep_rows, key=lambda r: (-r["near"], -r["found"], r["extra"]))[:20]
    for row in rows:
        mark = "  <- plan default" if (row["r_hi"] == 3.0 and row["min_dur_ms"] == 250
                                       and row["hang_ms"] == 120) else ""
        mark += "  <- chosen" if (row["r_hi"] == baseline.r_hi and row["min_dur_ms"] == baseline.min_dur_ms
                                 and row["hang_ms"] == baseline.hang_ms) else ""
        print(f"{row['r_hi']:>5.1f} {row['min_dur_ms']:>8.0f} {row['hang_ms']:>6.0f} "
              f"{row['near']:>8d} {row['found']:>6d} {row['frag']:>5d} {row['extra']:>6d}{mark}")
    print()
    print(f"Chosen parameters: R_HI={baseline.r_hi:g}, R_LO={baseline.r_lo:g}, "
          f"MIN_DUR={baseline.min_dur_ms:g} ms, HANG={baseline.hang_ms:g} ms, "
          f"MAX_DUR={baseline.max_dur_ms:g} ms, LOCKOUT={baseline.lockout_ms:g} ms")


def run_sweep(legacy_files, base_params):
    """Small sweep of the three knobs the plan calls out, scored on the legacy examples."""
    rows = []
    for r_hi in (2.5, 3.0, 4.0):
        for min_dur in (200.0, 250.0, 300.0):
            for hang in (80.0, 120.0, 200.0):
                params = SlideDetectorParams(
                    r_hi=r_hi, r_lo=base_params.r_lo, min_dur_ms=min_dur, hang_ms=hang,
                    max_dur_ms=base_params.max_dur_ms, lockout_ms=base_params.lockout_ms)
                near = found = frag = extra = 0
                for stem, wav_path, csv_path in legacy_files:
                    audio = load_legacy_audio(wav_path)
                    events, _detector = replay_slide_detector(audio, 16000, params, close_at_end=True)
                    marker0_s = None
                    if csv_path is not None:
                        audio_start_ns, markers, _accel = read_legacy_csv(csv_path)
                        if 0 in markers and audio_start_ns is not None:
                            marker0_s = (markers[0] - audio_start_ns) / 1e9 - LEGACY_CUT_SECONDS
                    if events:
                        found += 1
                    inside = 0
                    for event in events:
                        onset = event.onset_ns / 1e9
                        if marker0_s is not None and abs(onset - marker0_s) <= ON_TAP_TOLERANCE_S:
                            inside += 1
                        else:
                            extra += 1
                    if inside:
                        near += 1
                    frag += max(0, inside - 1)
                rows.append(dict(r_hi=r_hi, min_dur_ms=min_dur, hang_ms=hang,
                                 near=near, found=found, frag=frag, extra=extra))
    return rows


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", default=str(MARK_DIR / "SlideExamples"),
                        help="legacy 192 kHz slide examples")
    parser.add_argument("--recordings", default=str(MARK_DIR / "recordings"),
                        help="server dumps (checked for false slide detections)")
    parser.add_argument("--limit", type=int, default=0, help="limit the number of dumps replayed")
    parser.add_argument("--sweep", action="store_true", help="run the R_HI x MIN_DUR x HANG sweep")
    parser.add_argument("--out", default=str(MARK_DIR / "tools" / "calibration_report.txt"),
                        help="where the report is written")
    parser.add_argument("--r-hi", type=float, default=SlideDetectorParams.r_hi)
    parser.add_argument("--r-lo", type=float, default=SlideDetectorParams.r_lo)
    parser.add_argument("--min-dur-ms", type=float, default=SlideDetectorParams.min_dur_ms)
    parser.add_argument("--hang-ms", type=float, default=SlideDetectorParams.hang_ms)
    parser.add_argument("--max-dur-ms", type=float, default=SlideDetectorParams.max_dur_ms)
    parser.add_argument("--lockout-ms", type=float, default=SlideDetectorParams.lockout_ms)
    args = parser.parse_args()

    params = SlideDetectorParams(
        r_hi=args.r_hi, r_lo=args.r_lo, min_dur_ms=args.min_dur_ms, hang_ms=args.hang_ms,
        max_dur_ms=args.max_dur_ms, lockout_ms=args.lockout_ms)

    print("Slide detector calibration replay (Phase 1)")
    print(f"parameters: {json.dumps(params.to_sidecar(), sort_keys=True)}")

    examples_dir = Path(args.examples)
    legacy_files = legacy_slide_files(examples_dir) if examples_dir.is_dir() else []
    results = []
    for stem, wav_path, csv_path in legacy_files:
        try:
            results.append(analyse_legacy(stem, wav_path, csv_path, params))
        except Exception as error:      # keep going: one bad file must not stop the report
            print(f"  ! {stem}: {error}")

    if results:
        print_legacy_table(results)
    summary = summary_legacy(results) if results else {}

    dumps = []
    recordings_dir = Path(args.recordings)
    dump_paths = sorted(glob.glob(str(recordings_dir / "*" / "mic" / "*" / "*.wav")))
    if args.limit:
        dump_paths = dump_paths[:args.limit]
    for path in dump_paths:
        try:
            dumps.append(analyse_dump(path, params))
        except Exception as error:
            print(f"  ! {path}: {error}")
    if dumps:
        print_dump_table(dumps, "SERVER DUMPS: the slide detector must stay quiet on taps "
                                "(first 40 frames = the whole 0.4 s dump)")

    sweep_rows = run_sweep(legacy_files, params) if (args.sweep and legacy_files) else []
    if sweep_rows:
        print_sweep(sweep_rows, params)

    # ---- write the report next to the log
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("Slide detector calibration report\n")
        handle.write(f"parameters: {json.dumps(params.to_sidecar(), sort_keys=True)}\n\n")
        handle.write("legacy examples\n")
        for result in results:
            handle.write(json.dumps(dict(
                stem=result["stem"], has_csv=result["has_csv"], marker0_s=result["marker0_s"],
                events=[dict(onset_s=e.onset_ns / 1e9, duration_s=e.duration_s,
                             truncated=e.truncated) for e in result["events"]],
                rejected_short=result["rejected_short"], rejected_long=result["rejected_long"],
                old_fft_triggers=len(result["fft_hits"]),
            ), sort_keys=True) + "\n")
        handle.write("\nsummary\n")
        handle.write(json.dumps(summary, sort_keys=True, default=float) + "\n")
        if dumps:
            handle.write("\ndumps\n")
            for item in dumps:
                handle.write(json.dumps(item, default=float) + "\n")
        if sweep_rows:
            handle.write("\nsweep\n")
            for row in sweep_rows:
                handle.write(json.dumps(row, default=float) + "\n")
    print()
    print(f"report written to {out_path}")


if __name__ == "__main__":
    main()
