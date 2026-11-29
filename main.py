#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per *.in file in MAKEFUN_INPUT_DIR (default /input)
and writes one JSON line per *.out file in MAKEFUN_OUTPUT_DIR (default
/output).  Stdlib only, deterministic, no network, no randomness.
"""
import bisect
import json
import math
import os
import statistics
import sys


def med(xs):
    return statistics.median(xs)


def mad(xs, centre):
    if not xs:
        return 0.0
    return med([abs(x - centre) for x in xs])


def classify(ts, vals):
    try:
        n = len(ts)
        if n < 4:
            return {"label": "no_change", "onset_time": None}
        logs = [math.log10(v) for v in vals]
        # ---- 1. floor / inactive readings ----
        order = sorted(range(n), key=lambda i: logs[i])
        svals = [logs[i] for i in order]
        best_gap = -1.0
        best_j = -1
        for j in range(n - 1):
            if j + 1 > 0.6 * n:
                break
            g = svals[j + 1] - svals[j]
            if g > best_gap:
                best_gap = g
                best_j = j
        active_idx = list(range(n))
        if best_j >= 0 and best_gap >= 0.15:
            low_logs = svals[: best_j + 1]
            high_logs = svals[best_j + 1 :]
            low_med = med(low_logs)
            high_med = med(high_logs)
            diff = high_med - low_med
            if diff >= 0.3:
                ratio = 10.0 ** (-diff)
                accept = False
                if ratio <= 0.1:
                    accept = True
                elif ratio < 0.5:
                    # interleaved in time: at least 2 low readings inside
                    # the time span covered by the high readings
                    thr = (svals[best_j] + svals[best_j + 1]) / 2.0
                    high_ts = [ts[i] for i in range(n) if logs[i] > thr]
                    low_ts = [ts[i] for i in range(n) if logs[i] <= thr]
                    if high_ts:
                        lo, hi = min(high_ts), max(high_ts)
                        inside = sum(1 for t in low_ts if lo <= t <= hi)
                        if inside >= 2:
                            accept = True
                if accept:
                    thr = (svals[best_j] + svals[best_j + 1]) / 2.0
                    active_idx = [i for i in range(n) if logs[i] > thr]
        if not active_idx:
            return {"label": "insufficient_data", "onset_time": None}
        ats = [ts[i] for i in active_idx]
        alogs = [logs[i] for i in active_idx]
        m = len(active_idx)
        # ---- 2. glitches (value-only) ----
        glitch = [False] * m
        for i in range(m):
            neigh = []
            for d in (2, 1):
                if i - d >= 0:
                    neigh.append(alogs[i - d])
            for d in (1, 2):
                if i + d < m:
                    neigh.append(alogs[i + d])
            if neigh and abs(alogs[i] - med(neigh)) > 0.35:
                glitch[i] = True
        good = [i for i in range(m) if not glitch[i]]
        good_logs = [alogs[i] for i in good]
        # ---- 3. rules A and B ----
        if m < 15:
            return {"label": "insufficient_data", "onset_time": None}
        if ats[-1] - ats[0] < 14.0:
            return {"label": "insufficient_data", "onset_time": None}
        # ---- 4. change search ----
        # pre median maintained incrementally over non-glitch values
        sorted_pre = []
        best_elev = None
        best_k = None
        best_pre = None
        for k in range(m + 1):
            # pre = active[:k], post = active[k:]
            if k >= 1:
                # add active[k-1] to pre before evaluating split k
                if not glitch[k - 1]:
                    bisect.insort(sorted_pre, alogs[k - 1])
            if k < 6 or m - k < 7:
                continue
            if ats[k - 1] - ats[0] < 10.0:
                continue
            if ats[-1] - ats[k] < 14.0:
                continue
            if not sorted_pre:
                continue
            # sorted_pre is already sorted: median by index, O(1)
            _lp = len(sorted_pre)
            pre = sorted_pre[_lp // 2] if _lp % 2 else (sorted_pre[_lp // 2 - 1] + sorted_pre[_lp // 2]) / 2.0
            early = [alogs[j] for j in range(k, min(m, k + 8)) if not glitch[j]]
            if not early:
                continue
            elev = med(early) - pre
            if best_elev is None or elev > best_elev:
                best_elev = elev
                best_k = k
                best_pre = pre
        if best_elev is None or best_elev < 0.06:
            return rule_c(ats, alogs, glitch)
        k = best_k
        pre = best_pre
        post_logs = [alogs[j] for j in range(k, m) if not glitch[j]]
        post_ts = [ats[j] for j in range(k, m) if not glitch[j]]
        if len(post_logs) < 3:
            return rule_c(ats, alogs, glitch)
        # ---- 5. shape ----
        third = max(1, len(post_logs) // 3)
        first_med = med(post_logs[:third])
        last_med = med(post_logs[-third:])
        peak = post_logs[0]
        if len(post_logs) >= 5:
            peak = max(med(post_logs[i : i + 5]) for i in range(len(post_logs) - 4))
        else:
            peak = med(post_logs)
        _ = peak
        label = None
        # Recovery is "mostly" toward the earlier baseline: the last third
        # may sit up to 0.15 in log10 above pre (the dev spike case itself
        # recovers to 0.135 above pre, while the dev steps sit 0.55 above
        # pre or show no first-to-last fall at all, so 0.15 separates them).
        if abs(last_med - pre) <= 0.15 and first_med - last_med >= 0.08:
            # spike candidate: genuine multi-day elevation?
            elev_idx = [j for j in range(k, m) if not glitch[j] and alogs[j] > pre + 0.05]
            if len(elev_idx) >= 5 and ats[elev_idx[-1]] - ats[elev_idx[0]] >= 3.0:
                label = "spike_recovery"
            else:
                # only a brief transient: no confirmed change
                return rule_c(ats, alogs, glitch)
        elif last_med - first_med >= 0.05:
            label = "sustained_rise"
        else:
            label = "step_stable"
        # ---- 6. onset ----
        pre_logs = [alogs[j] for j in range(k) if not glitch[j]]
        # Baseline noise: a gradual rise inflates the MAD of the whole pre
        # set, so take the smaller of the full-pre MAD and the MAD of the
        # early half of the pre readings (the stable baseline before any
        # departure). Either alone estimates the same noise on a flat pre.
        pre_mad = mad(pre_logs, pre) if pre_logs else 0.0
        if len(pre_logs) >= 10:
            half = pre_logs[: max(10, len(pre_logs) // 2)]
            early_mad = mad(half, med(half))
            pre_mad = min(pre_mad, early_mad)
        thr = max(0.05, 2.5 * pre_mad)
        onset_i = None
        for i in range(0, k):
            w1 = [alogs[j] for j in range(i, min(m, i + 5)) if not glitch[j]]
            w2 = [alogs[j] for j in range(i + 2, min(m, i + 7)) if not glitch[j]]
            if len(w1) < 3 or len(w2) < 3:
                continue
            if med(w1) <= pre + thr:
                continue
            if med(w2) <= pre + thr:
                continue
            mid = [alogs[j] for j in range(i, k) if not glitch[j]]
            if not mid or med(mid) <= pre + thr / 2.0:
                continue
            onset_i = i
            break
        if onset_i is None:
            onset_i = k
        if onset_i == 0:
            onset = ats[0]
        else:
            onset = (ats[onset_i - 1] + ats[onset_i]) / 2.0
        onset = min(max(onset, ats[0]), ats[-1])
        return {"label": label, "onset_time": round(float(onset), 4)}
    except Exception:
        return {"label": "no_change", "onset_time": None}


def rule_c(ats, alogs, glitch):
    """Rule C: clear upward departure only at the very end."""
    try:
        m = len(ats)
        if m < 15:
            return {"label": "insufficient_data", "onset_time": None}
        tail_n = min(5, m)
        tail_start = m - tail_n
        earlier = [alogs[j] for j in range(tail_start) if not glitch[j]]
        if not earlier:
            return {"label": "no_change", "onset_time": None}
        base = med(earlier)
        base_mad = mad(earlier, base)
        thr = max(0.06, 3.0 * base_mad)
        elev_pos = []
        for j in range(tail_start, m):
            if not glitch[j] and alogs[j] > base + thr:
                elev_pos.append(j)
        if len(elev_pos) < 2:
            return {"label": "no_change", "onset_time": None}
        # transient guard: elevated readings followed by 2+ readings back
        # near baseline inside the tail means it decayed, not an end departure
        last_elev = elev_pos[-1]
        after = [j for j in range(last_elev + 1, m) if not glitch[j]]
        if len(after) >= 2 and med([alogs[j] for j in after]) <= base + thr:
            return {"label": "no_change", "onset_time": None}
        # return-to-earlier-high-regime guard: an earlier sustained high
        # regime at the tail level means this is a return, not a departure
        high_earlier = sum(1 for x in earlier if x > base + thr)
        if high_earlier >= 3:
            return {"label": "no_change", "onset_time": None}
        first_elev = elev_pos[0]
        # last pre-departure active timestamp (full active list, glitches in)
        if first_elev == 0:
            return {"label": "no_change", "onset_time": None}
        prev_ts = ats[first_elev - 1]
        mid = (prev_ts + ats[first_elev]) / 2.0
        if ats[-1] - mid < 7.0:
            return {"label": "insufficient_data", "onset_time": None}
        return {"label": "no_change", "onset_time": None}
    except Exception:
        return {"label": "no_change", "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            ts = data["timestamps"]
            vals = data["values"]
            if len(ts) != len(vals):
                raise ValueError("length mismatch")
            result = classify(ts, vals)
        except Exception:
            result = {"label": "no_change", "onset_time": None}
        try:
            with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
        except Exception:
            pass


if __name__ == "__main__":
    main()
