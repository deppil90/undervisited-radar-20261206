"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (JSON) and writes a ranked shortlist of at most 10 game
ids.  The grader mounts the case at /input/<id>.in and expects the answer at
/output/<id>.out; optional argv paths override that for local testing.

Method: a logistic model fitted on the kit's 12 public practice snapshots.
For every eligible game (under 25,000 visits) it scores the steadiness and
strength of its daily growth (log-linear trend and its fit, block-smoothed
trend, recent trend, level, favourites share, session length, age, spike
penalty), then ranks by the fitted breakout probability.  The list length
adapts to the week kind, read off the platform drift of established games:
no picks in a dead week (drift far below 1), a short list in a quiet week,
six in a normal week, ten in a viral week.
"""

import glob
import json
import math
import os
import sys

# Logistic weights fitted on the 12 public practice snapshots (lam=1.5).
# Feature order:
#  slope, r2, slope*r2, inc_frac, block_slope, block_r2, slope7, r2_7,
#  log10(med3), log10(fit_level), log10(visits), fav, sess, log(dsr),
#  log_ratio, spike, n_nonzero, drift, slope*drift, log10(need/30),
#  cv, slope*log10(med3)
W = [-5.553392, -0.516123, -0.206495, 0.975746, 0.124201, 0.35084,
     0.286854, -0.307699, 0.088724, -0.281949, 0.151271, 1.115048,
     0.408033, 0.481775, -1.075989, 0.086788, -0.80954, -0.193076,
     0.75579, -0.405265, 0.097186, -0.302702, 0.879741]
MU = [0.152516, 0.384775, 0.074829, 0.455682, 0.782021, 0.495431,
      0.145521, 0.359901, 1.984049, 1.927063, 3.500167, 0.517641,
      1.341058, 3.572775, 1.081104, 0.548479, 11.931613, 1.005453,
      0.18917, 3.49424, 0.385191, 0.409538]
SD = [0.869406, 0.335252, 0.658023, 0.193915, 2.626691, 0.382977,
      1.430731, 0.317191, 0.7223, 0.759785, 0.571671, 0.277384,
      0.665169, 1.581743, 1.931331, 0.624201, 4.02776, 0.138133,
      0.915961, 0.031042, 0.44419, 2.171734]


def ols(xs, ys):
    """Least-squares line through (xs, ys); returns (slope, intercept, r2)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    icept = my - slope * mx
    ssr = sum((y - (slope * x + icept)) ** 2 for x, y in zip(xs, ys))
    sst = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ssr / sst if sst > 0 else 0.0
    return slope, icept, r2


def log_fit(daily):
    """Log-linear trend of daily visits over the days with visits > 0."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) >= 3:
        slope, icept, r2 = ols([p[0] for p in pts], [p[1] for p in pts])
    else:
        slope, icept, r2 = 0.0, 0.0, 0.0
    return slope, icept, r2, len(pts)


def block_fit(daily):
    """Log-linear trend of 3-day block means (smooths one-day spikes)."""
    blocks = [sum(daily[i:i + 3]) / 3.0 for i in range(0, len(daily) - 2, 3)]
    pts = [(i, math.log(b)) for i, b in enumerate(blocks) if b > 0]
    if len(pts) >= 3:
        slope, _, r2 = ols([p[0] for p in pts], [p[1] for p in pts])
    else:
        slope, r2 = 0.0, 0.0
    return slope, r2


def recent_fit(daily):
    """Log-linear trend over the last 7 days."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily[-7:]) if v > 0]
    if len(pts) >= 3:
        slope, _, r2 = ols([p[0] for p in pts], [p[1] for p in pts])
    else:
        slope, r2 = 0.0, 0.0
    return slope, r2


def week_drift(games):
    """Median 2nd-week / 1st-week daily visits of established games.

    Falls back to all games with 14 counts, then to 1.0 (a flat week),
    when too few established games carry a full 14 days.
    """
    for pool in ([g for g in games if g.get("visits", 0) >= 25000],
                 list(games)):
        ratios = []
        for g in pool:
            d = g.get("daily_visits") or []
            if len(d) < 14:
                continue
            first = sum(d[:7])
            second = sum(d[7:])
            if first > 0:
                ratios.append(second / first)
        if len(ratios) >= 5:
            ratios.sort()
            m = len(ratios)
            return ratios[m // 2] if m % 2 else 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])
    return 1.0


def game_features(g, drift):
    d = g.get("daily_visits") or []
    visits = g.get("visits", 0)
    slope, icept, r2, n = log_fit(d)
    bslope, br2 = block_fit(d)
    s7, r27 = recent_fit(d)
    tail = sorted(d[-3:])
    if not tail:
        med3 = 0.0
    elif len(tail) % 2:
        med3 = float(tail[len(tail) // 2])
    else:
        med3 = 0.5 * (tail[len(tail) // 2 - 1] + tail[len(tail) // 2])
    fit_level = math.exp(icept + slope * 13) if n > 0 else 0.0
    last7 = d[-7:] if len(d) >= 7 else d
    m7 = sum(last7) / len(last7) if last7 else 0.0
    if len(d) >= 14:
        mprev = sum(d[-14:-7]) / 7.0
    else:
        mprev = sum(d[:7]) / len(d[:7]) if d[:7] else 0.0
    ratio = math.log((m7 + 1.0) / (mprev + 1.0))
    spike = math.log((max(d) + 1.0) / (med3 + 1.0)) if med3 > 0 else 0.0
    inc = 0
    tot = 0
    for a, b in zip(d, d[1:]):
        if a > 0 and b > 0:
            tot += 1
            if b > a:
                inc += 1
    incf = inc / tot if tot else 0.0
    nz = [v for v in d if v > 0]
    if len(nz) >= 3:
        mean_nz = sum(nz) / len(nz)
        var = sum((v - mean_nz) ** 2 for v in nz) / len(nz)
        cv = math.sqrt(var) / mean_nz if mean_nz > 0 else 0.0
    else:
        cv = 0.0
    fav = min(g.get("favorites", 0) / max(1, visits), 0.12)
    sess = min(g.get("avg_session_min", 0.0), 25.0)
    dsr = max(1, g.get("days_since_release", 1))
    need = max(1, 100000 - visits)
    logmed3 = math.log10(med3 + 1.0)
    return [
        slope * 10.0,
        r2,
        slope * 10.0 * r2,
        incf,
        bslope * 10.0,
        br2,
        s7 * 10.0,
        r27,
        logmed3,
        math.log10(fit_level + 1.0),
        math.log10(visits) if visits > 0 else 0.0,
        fav * 10.0,
        sess / 10.0,
        math.log(dsr),
        ratio,
        spike,
        float(n),
        drift,
        slope * 10.0 * drift,
        math.log10(need / 30.0),
        cv,
        slope * 10.0 * logmed3,
    ]


def breakout_prob(feats):
    z = W[0]
    for i, x in enumerate(feats):
        z += W[i + 1] * (x - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = week_drift(games)
    if drift < 0.89:
        k = 0
    elif drift < 0.985:
        k = 3
    elif drift < 1.10:
        k = 6
    else:
        k = 10
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        p = breakout_prob(game_features(g, drift))
        scored.append((-p, str(g.get("id", "")), p))
    scored.sort()
    return [gid for _, gid, _ in scored[:k]]


def main(argv):
    if len(argv) >= 3:
        inputs = [(argv[1], argv[2])]
    else:
        inputs = []
        for path in sorted(glob.glob("/input/*.in")):
            name = os.path.basename(path)[:-3]
            inputs.append((path, "/output/" + name + ".out"))
        if not inputs:
            for path in sorted(glob.glob("*.in")):
                name = os.path.basename(path)[:-3]
                inputs.append((path, name + ".out"))
    for in_path, out_path in inputs:
        with open(in_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        picks = rank_snapshot(snapshot)
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
