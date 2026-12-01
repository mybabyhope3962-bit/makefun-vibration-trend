"""Vibration trend classification and onset estimation.

Reads a UTF-8 JSON line {"timestamps": [...], "values": [...]} from each .in
file in MAKEFUN_INPUT_DIR (default /input) and writes {"label": ...,
"onset_time": ...} as a JSON line to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  All statistics are robust (medians / MAD) and computed in
log space, because the amplitudes carry multiplicative noise, daily/weekly
cycles, recurring operating levels, isolated glitches, restart transients and
low inactive ("floor") readings.
"""

import json
import math
import os
from statistics import median

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _mad_sigma(logs):
    """Robust noise scale of a log series (MAD -> sigma), floored/capped."""
    if len(logs) < 3:
        return 0.05
    med = median(logs)
    mad = median([abs(x - med) for x in logs])
    return min(max(1.4826 * mad, 0.025), 0.22)


def _med(vals):
    return median(vals) if vals else 0.0


# --------------------------------------------------------------------------
# preprocessing: floor (inactive) readings and glitches
# --------------------------------------------------------------------------

def _floor_mask(values):
    """True where a reading is a low inactive (floor) reading.

    Two detectors, both looking for a low cluster well separated from the
    active level:
      1. the largest multiplicative gap in the lower 65% of sorted values;
      2. a low cluster under 0.35x the overall median whose own median sits
         under 0.30x the median of the rest.
    """
    n = len(values)
    mask = [False] * n
    if n < 4:
        return mask
    s = sorted(values)
    med_all = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    # 1) gap split
    limit = int(0.65 * n)
    best_i, best_ratio = -1, 2.5
    for i in range(limit):
        if s[i] > 0 and s[i] < 0.45 * med_all:
            ratio = s[i + 1] / s[i]
            if ratio >= best_ratio:
                best_i, best_ratio = i, ratio
    if best_i >= 0 and best_i + 1 <= 0.60 * n:
        thr = s[best_i]
        mask = [v <= thr for v in values]

    # 2) low-cluster split on what remains, but only when the low readings
    # are interleaved through the whole series (short inactive blips).
    # A low cluster forming one contiguous early block is a genuine low
    # baseline before a step, not a floor, and is kept.
    rest = [v for v, m in zip(values, mask) if not m]
    if len(rest) >= 8:
        med_rest = median(rest)
        thr2 = 0.35 * med_rest
        low_pos = [i for i, v in enumerate(rest) if v < thr2]
        if len(low_pos) >= 3 and len(low_pos) >= 0.10 * len(rest):
            others = [v for v in rest if v >= thr2]
            third = len(rest) / 3.0
            interleaved = (low_pos[0] < third and low_pos[-1] >= 2 * third)
            if others and interleaved and \
                    median([rest[i] for i in low_pos]) < 0.30 * median(others):
                mask = [m or (v < thr2) for v, m in zip(values, mask)]
    return mask


def _glitch_mask(logs):
    """True where an active reading is an isolated glitch: it deviates from
    both neighbours by >0.9 in log space while the neighbours agree with
    each other.  Genuine steps/spikes (width >= 2) survive."""
    n = len(logs)
    mask = [False] * n
    for i in range(1, n - 1):
        a, b, c = logs[i - 1], logs[i], logs[i + 1]
        if abs(a - c) <= 0.35 and abs(b - a) > 0.9 and abs(b - c) > 0.9:
            mask[i] = True
    return mask


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------

def classify(times, values):
    n = len(times)
    if n < 15:
        return "insufficient_data", None

    floor = _floor_mask(values)
    act_t = [t for t, f in zip(times, floor) if not f]
    act_v = [v for v, f in zip(values, floor) if not f]

    # Rule A: fewer than 15 active readings (glitches during active periods
    # count; only low inactive readings are excluded).
    if len(act_t) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (active glitches keep timestamps).
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    act_logs = [math.log(v) if v > 0 else -30.0 for v in act_v]
    glitch = _glitch_mask(act_logs)
    ct = [t for t, g in zip(act_t, glitch) if not g]       # clean times
    cl = [x for x, g in zip(act_logs, glitch) if not g]    # clean log values
    nc = len(ct)
    if nc < 10:
        return "no_change", None

    span = act_t[-1] - act_t[0]

    # ---- baseline from the early part of the series ----------------------
    limit_time = act_t[0] + max(10.0, 0.15 * span)
    base_idx = [i for i in range(nc) if ct[i] <= limit_time]
    if len(base_idx) < 8:
        base_idx = list(range(min(nc, 10)))
    cap = max(6, nc // 4)
    if len(base_idx) > cap:
        base_idx = base_idx[:cap]
    raw_base = [cl[i] for i in base_idx]
    # trim a start-of-series restart transient (a few high readings that
    # decay) out of the baseline estimate
    m1 = median(raw_base)
    base_logs = [x for x in raw_base if x <= m1 + 0.25]
    if len(base_logs) < 4:
        base_logs = raw_base
    b0 = median(base_logs)
    sigma0 = _mad_sigma(base_logs)
    below = [b0 - x for x in base_logs if x <= b0]
    if len(below) >= 3:
        one_sided = 1.4826 * median(below)
        sigma0 = min(sigma0, max(2.0 * one_sided, 0.025))
    d_det = max(0.13, 1.35 * sigma0)          # departure threshold (log)
    thr = b0 + d_det

    # ---- scan for the first persistent upward departure ------------------
    # Persistence is judged over a time window (not a reading count), so
    # that dense sampling cannot make a weekly cycle or a noise burst look
    # sustained: the median level over the next W days must stay elevated.
    W = max(3.0, min(10.0, 0.08 * span))

    def persistent(k):
        seg = []
        j = k
        while j < nc and ct[j] <= ct[k] + W and len(seg) < 400:
            seg.append(cl[j])
            j += 1
        if len(seg) < 3:
            seg = cl[k:k + 5]
        if len(seg) > 40:
            step = len(seg) / 40.0
            seg = [seg[int(i * step)] for i in range(40)]
        return len(seg) >= 3 and median(seg) > b0 + 0.85 * d_det

    onset_k = None        # first confirmed change (clean index)
    tail_k = None         # first unconfirmable (tail) departure
    k = 0
    while k < nc:
        if cl[k] <= thr or not persistent(k):
            k += 1
            continue
        # pre-onset confirmation: >=6 active readings strictly before,
        # spanning >=10 days
        pre = [t for t in act_t if t < ct[k]]
        if len(pre) < 6 or pre[-1] - act_t[0] < 10.0:
            k += 1
            continue  # e.g. a restart transient at the very start
        # restart transient: the elevation starts right after a long
        # inactive gap and is gone again within a few days -> skip past it
        if pre and ct[k] - pre[-1] >= 3.0:
            r = k + 1
            while r < nc and ct[r] - ct[k] < 5.0:
                seg = cl[r:r + 5]
                if len(seg) >= 3 and median(seg) < b0 + 0.5 * d_det \
                        and ct[r] - ct[k] >= 2.0:
                    break
                r += 1
            if r < nc and ct[r] - ct[k] < 5.0:
                k = r
                continue
        # post-onset confirmation: >=7 active readings at/after onset,
        # spanning >=14 days
        post = [t for t in act_t if t >= ct[k]]
        if len(post) >= 7 and act_t[-1] - ct[k] >= 14.0:
            onset_k = k
        else:
            tail_k = k
        break

    if onset_k is None:
        if tail_k is not None:
            return _tail_verdict(tail_k, act_t, ct, cl, b0, d_det)
        return "no_change", None

    k = onset_k
    onset_time = _bracket_onset(act_t, ct[k])

    # ---- shape of the confirmed change -----------------------------------
    post_t = ct[k:]
    post_l = cl[k:]
    npost = len(post_l)

    # peak level: best block median over W-day blocks of the post segment
    peak = post_l[0]
    block = []
    block_end = post_t[0] + W
    for t, x in zip(post_t, post_l):
        if t > block_end and block:
            peak = max(peak, median(block))
            block = []
            while t > block_end:
                block_end += W
        block.append(x)
    if block:
        peak = max(peak, median(block))

    # end level: the last max(W, 20% of the post span) days of the series
    tail = [x for t, x in zip(post_t, post_l)
            if t >= post_t[-1] - max(W, 0.2 * (post_t[-1] - post_t[0]))]
    if len(tail) < 4:
        tail = post_l[-max(4, npost // 4):]
    end_level = median(tail)

    # spike: peaks and recovers fully or mostly toward the baseline
    # (end level back below 55% of the peak's log gain over the baseline)
    if peak > thr and end_level < b0 + 0.55 * (peak - b0):
        return "spike_recovery", onset_time

    # still rising?  compare the level late in the post span with mid-post
    post_span = post_t[-1] - post_t[0]
    if post_span > 0 and npost >= 8:
        mid = [x for t, x in zip(post_t, post_l)
               if post_t[0] + 0.35 * post_span <= t <= post_t[0] + 0.60 * post_span]
        late = [x for t, x in zip(post_t, post_l)
                if t >= post_t[0] + 0.75 * post_span]
        if mid and late and median(late) - median(mid) > max(0.08, 1.1 * sigma0):
            return _rise_onset(act_t, ct, cl, k, b0, end_level)

    # negligible-drift guard: if the pre-onset segment itself was already
    # creeping up and had nearly reached the post level before the
    # "onset", there is no abrupt transition to report -> drift
    pre_l = cl[:k]
    if len(pre_l) >= 8:
        q = max(3, len(pre_l) // 4)
        late_pre = median(pre_l[-q:])
        early_pre = median(pre_l[:q])
        if late_pre > b0 + 0.55 * d_det \
                and late_pre - early_pre > 0.5 * d_det \
                and median(post_l) - b0 < 2.0 * d_det:
            return "no_change", None

    return "step_stable", onset_time


def _bracket_onset(act_t, t_first):
    """Midpoint of the adjacent active readings bracketing the departure
    (the first elevated reading's own time if it is the first active one)."""
    prev = None
    for t in act_t:
        if t < t_first:
            prev = t
        else:
            break
    if prev is None:
        return t_first
    return 0.5 * (prev + t_first)


def _rise_onset(act_t, ct, cl, k, b0, end_level):
    """Refine the onset of a sustained rise: the rise leaves the baseline
    gradually, so place the onset where the level first reaches ~15% of the
    total log gain over the baseline."""
    gain = end_level - b0
    if gain <= 0:
        return "sustained_rise", _bracket_onset(act_t, ct[k])
    target = b0 + 0.13 * gain
    r = k
    for i in range(k, len(ct)):
        if cl[i] >= target:
            r = i
            break
    return "sustained_rise", _bracket_onset(act_t, ct[r])


def _tail_verdict(k, act_t, ct, cl, b0, d_det):
    """An upward departure exists only in the tail and cannot be confirmed
    (>=7 post readings spanning >=14 days).  Rule C and the ambiguous zone
    between C and confirmation both read as insufficient_data; lone glitches,
    restart transients and returns to an earlier high regime do not."""
    tail = cl[k:]
    if len(tail) < 2:
        return "no_change", None                      # lone elevated reading
    tail_level = median(tail)
    if tail_level <= b0 + 0.7 * d_det:
        return "no_change", None                      # noise, not a departure

    prev = None
    for t in act_t:
        if t < ct[k]:
            prev = t
        else:
            break
    if prev is None:
        return "insufficient_data", None
    midpoint = 0.5 * (prev + ct[k])

    # return to an earlier high regime does not trigger rule C
    for i in range(k):
        if cl[i] >= tail_level - 0.05 and ct[i] < ct[k] - 7.0:
            return "no_change", None

    # restart transient: elevation starts right after a long inactive gap
    # and decays back toward the baseline
    peak = max(tail)
    if ct[k] - prev >= 3.0 and tail[-1] < b0 + 0.5 * (peak - b0):
        return "no_change", None

    # rule C (2-5 elevated readings, midpoint-to-end < 7 days) and the
    # ambiguous zone (6 readings, or spans of 7 to <14 days) alike
    _ = act_t[-1] - midpoint
    return "insufficient_data", None


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.readline())
    times = [float(x) for x in data["timestamps"]]
    values = [float(x) for x in data["values"]]
    label, onset = classify(times, values)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
