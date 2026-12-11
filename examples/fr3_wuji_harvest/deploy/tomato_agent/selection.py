"""Select measured observations for pending RTC requests in the Agent runner."""

from bisect import bisect_left
from contextlib import nullcontext
from copy import copy
from operator import attrgetter
import sys
import time

_STAMP = attrgetter("stamp")
_CAMERAS = ("cam0", "cam1", "cam2")
_NORMAL_MARGIN_SECONDS = .005


def _native_group(histories, anchor):
    """Nearest original sample for each source, preferring older on ties."""
    group = {}
    for key, history in histories.items():
        right = bisect_left(history, anchor, key=_STAMP)
        if right == len(history) or (
            right > 0 and anchor - history[right - 1].stamp <= history[right].stamp - anchor
        ):
            right -= 1
        group[key] = history[right]
    return group


def _record_unavailable(diagnostics, reason, histories, wall, mono):
    if diagnostics is not None:
        diagnostics["reason"] = reason
        diagnostics["latest"] = {
            key: {
                "stamp": samples[-1].stamp,
                "received": samples[-1].received,
                "age_ms": (wall - samples[-1].stamp) * 1000,
                "buffer_wait_ms": (mono - samples[-1].received) * 1000,
            } if samples else None
            for key, samples in histories.items()
        }
    return None


def select_fresh_samples(histories, *, now_wall, now_mono, max_age, max_skew, live_limits,
                         diagnostics=None, image_sources=_CAMERAS):
    """Keep the native synchronized group when it has 5 ms of send headroom.

    Otherwise maximize the oldest source stamp, then minimize group skew.
    Histories are in ascending stamp order. A subset of cameras can be
    passed to replay recorded timing.
    """
    def reject(reason):
        return _record_unavailable(diagnostics, reason, histories, now_wall, now_mono)

    if diagnostics is not None:
        diagnostics.clear()
    if not histories:
        return reject("missing_sources")
    candidates = {}
    for key, history in histories.items():
        if not history:
            return reject("missing:" + key)
        latest = history[-1]
        limit = live_limits[key]
        if not 0 <= now_mono - latest.received <= limit or now_wall - latest.stamp > limit:
            return reject("stale_latest:" + key)
        valid = []
        age_limit = min(max_age, limit)
        for sample in reversed(history):
            age = now_wall - sample.stamp
            if age > age_limit:
                break
            if 0 <= age and 0 <= now_mono - sample.received <= limit:
                valid.append(sample)
        if not valid:
            return reject("no_fresh_sample:" + key)
        candidates[key] = valid

    anchor = min((histories[key][-1].stamp for key in image_sources if key in histories), default=None)
    if anchor is not None and 0 <= now_wall - anchor <= max_age - _NORMAL_MARGIN_SECONDS:
        native = _native_group(histories, anchor)
        stamps = [item.stamp for item in native.values()]
        if max(stamps) - min(stamps) <= max_skew and all(
            0 <= now_wall - item.stamp <= min(live_limits[key], max_age - _NORMAL_MARGIN_SECONDS)
            and 0 <= now_mono - item.received <= live_limits[key]
            for key, item in native.items()
        ):
            return native

    # A sample later than the oldest latest sample plus max_skew cannot
    # participate in this or any earlier group. Move only those cursors back.
    index = dict.fromkeys(candidates, 0)
    while True:
        floor = min(items[index[key]].stamp for key, items in candidates.items())
        moved = False
        for key, items in candidates.items():
            while items[index[key]].stamp - floor > max_skew:
                index[key] += 1
                if index[key] == len(items):
                    return reject("timestamp_skew")
                moved = True
        if not moved:
            break

    selected = {}
    for key, items in candidates.items():
        i = index[key]
        while i + 1 < len(items) and items[i + 1].stamp >= floor:
            i += 1
        selected[key] = items[i]
    return selected


def fresh_snapshot(store, *, budget_seconds=0.07, now_wall=None, now_mono=None, diagnostics=None):
    """Return an RTC candidate or None. The sender must check age after packing.

    Use the actual module of the running ObservationBuffer. The live runner
    replaces its prompt in that module before collecting observations.
    """
    native = sys.modules[store.snapshot.__module__]
    with store.lock:
        wall = time.time() if now_wall is None else now_wall
        mono = time.monotonic() if now_mono is None else now_mono
        view = copy(store)
        histories = {key: tuple(history) for key, history in store.buffers.items()}
    # Native snapshot checks host clock continuity first. An empty or aged
    # history below would otherwise hide that diagnostic before snapshot runs.
    if view.clock_offset is not None and abs(wall - mono - view.clock_offset) > .05:
        if diagnostics is not None:
            diagnostics.clear()
        return _record_unavailable(diagnostics, "clock_jump", histories, wall, mono)
    live_limits = {key: view.max_age if key in native.IMAGE_KEYS else view.state_live_age for key in histories}
    selected = select_fresh_samples(
        histories, now_wall=wall, now_mono=mono, max_age=min(view.max_age, budget_seconds),
        max_skew=view.max_skew, live_limits=live_limits, diagnostics=diagnostics, image_sources=native.IMAGE_KEYS,
    )
    if selected is None:
        return None

    # Reuse the producer's clock, synchronization, prompt, array layout and
    # metadata contract. Only the temporary view sees the selected samples.
    view.buffers = {key: (sample,) for key, sample in selected.items()}
    view.lock = nullcontext()
    try:
        obs, metadata = view.snapshot(now_wall=wall, now_mono=mono)
    except native.ObservationUnavailableError as error:
        return _record_unavailable(diagnostics, str(error), histories, wall, mono)

    # Match observe.main's camera anchor whenever that real stamp is current.
    # If every latest camera is ahead of wall time, use the actual selected
    # frame anchor produced by native snapshot above.
    native_anchor = min(histories[key][-1].stamp for key in native.IMAGE_KEYS)
    if 0 <= wall - native_anchor <= min(view.max_age, budget_seconds):
        metadata["target_stamp"] = native_anchor

    # Snapshot's "latest" describes the live buffers, including newer samples
    # beyond the selected group. Keep both timestamps available for diagnosis.
    for key, sample in selected.items():
        latest = histories[key][-1]
        if latest is not sample:
            age, wait = wall - latest.stamp, mono - latest.received
            metadata["latest"][key] = {
                "stamp": latest.stamp,
                "age_seconds": age,
                "buffer_wait_seconds": wait,
                "age_at_buffer_receipt_seconds": age - wait,
                "producer_received_wall": latest.producer_received,
            }
    return obs, metadata
