"""Read-only replay of camera timing at a failed RTC dispatch.

Run with RUN_DIR VIDEO_DIR. The three recorder streams are an independent
subscriber. Poll phases and per-observation work time are modeled; the four
joint histories at rejected polls were never recorded in this run.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .selection import select_fresh_samples
else:
    from selection import select_fresh_samples


CAMERAS = ("cam0", "cam1", "cam2")
SEND_BUDGET = 0.070


@dataclass(frozen=True)
class Stamp:
    stamp: float
    received: float


def json_file(path):
    return json.loads(path.read_text())


def recorded_streams(video):
    streams = {}
    for camera in CAMERAS:
        rows = []
        with (video / (camera + ".jsonl")).open() as handle:
            for line in handle:
                row = json.loads(line)
                sample = Stamp(row["source_timestamp_ns"] / 1e9, row["received_timestamp_ns"] / 1e9)
                if rows and (sample.received < rows[-1].received or sample.stamp <= rows[-1].stamp):
                    raise ValueError(f"nonmonotonic timing in {camera}")
                rows.append(sample)
        if not rows:
            raise ValueError(f"no recorded samples in {camera}")
        streams[camera] = rows
    return streams


def recorded_admissions(run, last_number, limits):
    checks = []
    for number in range(1, last_number + 1):
        history = json_file(run / f"chunk-{number:04d}/admission.json")
        meta = history["observation_metadata"]
        samples = meta["samples"]
        if set(samples) != set(CAMERAS) | {"left_arm", "right_arm", "left_hand", "right_hand"}:
            raise ValueError(f"incomplete recorded observation in chunk {number}")
        earliest = min(entry["stamp"] for entry in samples.values())
        # The deployment sets observation_time = sent_monotonic - max(source_age).
        offset = earliest - history["observation_time"]
        sent_wall = offset + history["sent_time"]
        snapshot_wall = max(entry["stamp"] + entry["age_seconds"] for entry in samples.values())
        histories = {}
        live_limits = {}
        for key, selected in samples.items():
            unique = {
                entry["stamp"]: Stamp(entry["stamp"], entry["stamp"] + entry["age_at_buffer_receipt_seconds"])
                for entry in (selected, meta["latest"][key])
            }
            histories[key] = sorted(unique.values(), key=lambda entry: entry.stamp)
            live_limits[key] = limits["sample_max_age_seconds" if key in CAMERAS else "latest_state_max_age_seconds"]
        selected = select_fresh_samples(
            histories, now_wall=snapshot_wall, now_mono=snapshot_wall, max_age=SEND_BUDGET,
            max_skew=limits["max_skew_seconds"], live_limits=live_limits,
        )
        passes = selected is not None and all(0 <= sent_wall - sample.stamp <= SEND_BUDGET for sample in selected.values())
        unchanged = selected is not None and all(sample.stamp == samples[key]["stamp"] for key, sample in selected.items())
        checks.append({"number": number, "offset": offset, "passed": passes, "same": unchanged})
    return checks


def camera_timing(streams, start, end):
    result = {}
    for camera, rows in streams.items():
        lags = [(sample.received - sample.stamp) * 1000 for sample in rows if start <= sample.stamp < end]
        if not lags:
            raise ValueError(f"no source timestamps inside the fault interval for {camera}")
        result[camera] = {"frames": len(lags), "median_ms": round(median(lags), 3),
                          "max_ms": round(max(lags), 3), "exceeded_70_ms_on_recorder_receipt": sum(x > 70 for x in lags)}
    return result


def replay_phase(streams, *, start, ref_start, nodes, hz, delay, poll, phase, work, max_skew, max_live_age):
    # Use the recorder's host clock as a common replay coordinate. No samples
    # may enter a history before their recorded receipt. Warm up the legacy
    # anchor deduplication across the first request poll.
    histories = {key: deque(maxlen=24) for key in CAMERAS}
    live_limits = dict.fromkeys(CAMERAS, max_live_age)
    indices = dict.fromkeys(CAMERAS, 0)
    prior_anchor = None
    seen = {"previous": set(), "repaired": set()}
    times = {"previous": [], "repaired": []}
    end = ref_start + nodes / hz
    for tick in range(-2, math.ceil((end - start) / poll)):
        now = start + phase + tick * poll
        for key, rows in streams.items():
            idx = indices[key]
            while idx < len(rows) and rows[idx].received <= now:
                histories[key].append(rows[idx])
                idx += 1
            indices[key] = idx
        if not all(histories.values()):
            continue
        anchor = min(h[-1].stamp for h in histories.values())
        nearest = {key: min(h, key=lambda s: abs(s.stamp - anchor)) for key, h in histories.items()}
        nearest_stamps = [s.stamp for s in nearest.values()]
        baseline_valid = (
            all(now - h[-1].received <= max_live_age and now - h[-1].stamp <= max_live_age for h in histories.values())
            and max(nearest_stamps) - min(nearest_stamps) <= max_skew
            and all(-0.020 <= now - stamp <= max_live_age for stamp in nearest_stamps)
        )
        old_selection = None
        if baseline_valid and anchor != prior_anchor:
            prior_anchor = anchor
            old_selection = nearest
        if now < start:
            continue
        # FastConsumer requires enough future_nodes for its rolling delay
        # estimate, in addition to an unexpired reference. Account for the
        # assumed preparation time conservatively at both gates.
        remaining = math.ceil(nodes - (now + work - ref_start) * hz - 1e-10)
        if remaining < delay:
            break
        selected = select_fresh_samples(
            histories, now_wall=now, now_mono=now, max_age=SEND_BUDGET, max_skew=max_skew, live_limits=live_limits,
        )
        for name, candidate in (("previous", old_selection), ("repaired", selected)):
            if candidate is None:
                continue
            stamps = tuple(candidate[key].stamp for key in CAMERAS)
            if min(stamps) < now + work - SEND_BUDGET or max(stamps) > now or max(stamps) - min(stamps) > max_skew:
                continue
            if stamps not in seen[name]:
                seen[name].add(stamps)
                times[name].append({
                    "start_after_trigger_ms": round((now - start) * 1000, 3),
                    "remaining_reference_steps_at_send": remaining,
                    "selected_age_ms": {key: round((now - candidate[key].stamp) * 1000, 3) for key in CAMERAS},
                    "nearest_to_anchor_age_ms": {key: round((now - nearest[key].stamp) * 1000, 3) for key in CAMERAS},
                })
    return {name: {"unique_camera_combinations": len(values), "first": values[0] if values else None}
            for name, values in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("--work-ms", type=float, default=2, help="assumed selection-to-send time in ms")
    args = parser.parse_args()
    if not math.isfinite(args.work_ms) or args.work_ms < 0:
        parser.error("--work-ms must be finite and nonnegative")
    run = args.run_dir
    report = json_file(run / "fast-report.json")
    observation = json_file(run / "observation/report.json")
    limits = observation["limits"]
    period = observation["poll_interval_seconds"]
    dispatch = report["rtc_dispatch"]
    number = dispatch["request_number"]
    with (run / "control/events.jsonl").open() as handle:
        event = next(row for line in handle if (row := json.loads(line)).get("event") == "infer"
                     and row.get("number") == number)
    prefix = len(event["rtc_previous_actions"])
    hz = report["source_hz"]
    # Same delay history as FastConsumer. First vanilla RTT seeds the window.
    options = report["options"]
    recent = deque([options["rtc_initial_delay_steps"]], maxlen=options["rtc_delay_buffer_size"])
    initial = json_file(run / "chunk-0001/admission.json")
    recent.append(math.ceil((initial["received_time"] - initial["sent_time"]) * hz - 1e-10))
    recent.extend(chunk["rtc"]["actual_delay_steps"] for chunk in report["chunks"]
                  if "rtc" in chunk and chunk["number"] < number)
    delay = max(recent)
    admissions = recorded_admissions(run, number - 1, limits)
    offset = admissions[-1]["offset"]
    start = offset + event["triggered_at"]
    ref_start = offset + event["rtc_reference_time"]
    fault_time = ref_start + dispatch["reference_elapsed_ms"] / 1000
    streams = recorded_streams(args.video_dir)
    if not all(rows[0].received < start < fault_time < rows[-1].received for rows in streams.values()):
        raise ValueError("recordings do not cover this run's dispatch interval")
    phases = []
    for index in range(5):
        phase = period * index / 5
        match = replay_phase(streams, start=start, ref_start=ref_start, nodes=prefix, hz=hz, delay=delay, poll=period,
                             phase=phase, work=args.work_ms / 1000, max_skew=limits["max_skew_seconds"],
                             max_live_age=limits["sample_max_age_seconds"])
        phases.append({"poll_phase_ms": round(phase * 1000, 3), **match})
    result = {
        "run": run.name, "video": args.video_dir.name, "failed_request": number, "original_dispatch": dispatch,
        "evidence": "Camera combinations use recorder receipt times, not the executor socket. "
                    "Poll phases and work time are modeled. Four joint histories at rejected polls are unavailable.",
        "reference_steps": prefix, "policy_hz": hz, "required_delay_steps": delay,
        "reference_exhaustion_ms": round(prefix / hz * 1000, 3),
        "latest_send_ms_from_reference_exclusive": round((prefix - delay + 1) / hz * 1000, 3),
        "seven_source_recorded_admissions": {"checked": len(admissions),
                                             "passed": sum(entry["passed"] for entry in admissions),
                                             "all_seven_original_source_stamps_preserved": sum(entry["same"] for entry in admissions),
                                             "scope": "Only each source's selected and latest observations survived. "
                                                      "Select at the recorded snapshot, check age at the recorded send."},
        "camera_delays_in_fault_window_by_source_timestamp": camera_timing(streams, start, fault_time),
        "modeled_work_ms": args.work_ms, "poll_interval_ms": period * 1000, "phases": phases,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
