"""Undervisited Radar: rank the games most likely to break out.

Approach, fitted on the 12 public practice snapshots:
  1. Regime of the week.  The whole platform's daily visits drift up in a
     viral week, stay flat in a normal week, drift down in a quiet week, and
     fall fastest in a week where nothing breaks out.  Two drift ratios --
     over all games and over established games (25k+ visits) -- separate the
     four regimes cleanly on the practice data.
  2. Per-game physics.  For every eligible game (visits < 25000) project its
     visits over the next 30 days: take a robust recent level (mean of the
     last three non-zero days), a growth rate from the two halves of its
     history, and grow it for ten days before levelling off.  A second
     projection uses a log-linear fit over the last seven days.  Coverage is
     projected 30-day visits divided by the visits still needed to reach
     100,000.  Single-day spikers (one day >= 3x the previous day) and young
     launch faders (age <= 14 with a very high first day) never break out in
     the practice data, so they are filtered out.
  3. Breakout probability.  A small logistic model over log coverage,
     growth, session length, favourite share and a young-game term, with one
     intercept per regime.  Session length and favourite share are capped so
     outliers cannot dominate, and very low favourite share / session length
     carry an extra penalty: a high projected coverage means little without
     staying power.  Probabilities are squared to sharpen them; the sharp
     version picks the list length better.
  4. List length.  Score per rank is 1/log2(i+1), and the denominator grows
     with max(picks, breakouts), so extra picks cost points.  Given the
     regime's distribution over the number of breakouts, choose the prefix
     length (0..10) with the highest expected score.  An empty list wins when
     the week looks like a no-breakout week.

Reads one snapshot JSON from /input/<id>.in (or a path given on the command
line) and writes {"ranked": [...]} to /output/<id>.out.  Deterministic:
no randomness, no clock, no network; standard library only.
"""

import json
import math
import os
import sys

# rank weights: a correct pick at rank i (1-based) earns 1/log2(i+1)
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]

# logistic model, fitted on the 12 practice snapshots (see module docstring).
# feature order: log cov, log cov2, growth, sess/10, fav*5, young,
# young*sess/10, fav<0.03, sess<6
INTERCEPT = {"quiet": -1.322, "normal": -0.828, "viral": 0.04}
COEF = [1.3556, 0.3395, 0.1099, 0.4612, 0.3634, -0.0219, 0.3545, -0.8032, -0.4582]

# regime drift thresholds (platform last-3-days / first-3-days totals)
NONE_BIG = 0.93    # established-games drift below this: nothing breaks out
VIRAL_BIG = 1.18   # established-games drift above this: viral week
NORMAL_PLAT = 1.285  # all-games drift above this (and not viral): normal week

SPIKE_JUMP = 3.0   # one day >= 3x the previous day: a spike that fades
FADER_AGE = 14     # young launch fader: age <= 14 ...
FADER_FIRST = 1500  # ... with a first day at or above this level
BREAKOUT_TARGET = 100000
ELIGIBLE_BELOW = 25000


def loglin_slope(ys):
    """Slope per day of log(visits) over the given daily counts."""
    n = len(ys)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    ly = [math.log(max(1.0, y)) for y in ys]
    my = sum(ly) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ly)) / den


def project(level, growth, days=30, grow_days=10, cap_mult=4.0):
    """Visits over the next `days` days from `level`, growing at `growth`
    per day for `grow_days` days (capped at cap_mult * level), then flat."""
    total = 0.0
    rate = level
    cap = level * cap_mult
    for t in range(days):
        total += rate
        if t < grow_days:
            nxt = rate * math.exp(growth)
            rate = nxt if nxt < cap else cap
    return total


def game_features(g):
    """Feature dict for one game record."""
    dv = g["daily_visits"]
    visits = g["visits"]
    nz = [x for x in dv if x > 0]
    n = len(nz)
    # biggest single-day multiplicative jump (from a positive previous day)
    jump = 0.0
    for i in range(1, len(dv)):
        if dv[i - 1] > 0 and dv[i] > 0:
            r = dv[i] / dv[i - 1]
            if r > jump:
                jump = r
    # robust recent level: mean of the last three non-zero days
    last3 = nz[-3:] if n >= 3 else nz
    base = sum(last3) / len(last3) if last3 else 0.0
    # growth rate: log ratio of the two halves of the observed history
    if n >= 4:
        h = n // 2
        m1 = sum(nz[:h]) / h
        m2 = sum(nz[h:]) / (n - h)
        dist = (n - 1) / 2.0
        growth = math.log(m2 / m1) / dist if m1 > 0 and m2 > 0 else 0.0
    else:
        growth = 0.0
    growth = max(-0.15, min(0.15, growth))
    need = BREAKOUT_TARGET - visits
    cov = project(base, growth) / need if need > 0 else 0.0
    # second projection: log-linear fit over the last seven days
    pts = nz[-7:]
    g7 = loglin_slope(pts)
    if len(pts) >= 3:
        mid = (len(pts) - 1) / 2.0
        ly = [math.log(max(1.0, y)) for y in pts]
        my = sum(ly) / len(ly)
        level_fit = math.exp(my + g7 * ((len(pts) - 1) - mid))
    else:
        level_fit = pts[-1] if pts else 0.0
    g7c = max(-0.15, min(0.30, g7))
    cov2 = project(level_fit, g7c) / need if need > 0 else 0.0
    fav = g["favorites"] / visits if visits else 0.0
    return {
        "id": g["id"],
        "nz": n,
        "age": g["days_since_release"],
        "sess": g["avg_session_min"],
        "fav": fav,
        "growth": growth,
        "jump": jump,
        "first_nz": nz[0] if nz else 0,
        "cov": cov,
        "cov2": cov2,
    }


def regime_of(games):
    """Classify the week's regime from platform drift ratios."""
    L = len(games[0]["daily_visits"])
    days = [sum(g["daily_visits"][d] for g in games) for d in range(L)]
    first = sum(days[:3]) / 3.0
    last = sum(days[-3:]) / 3.0
    plat = last / first if first > 0 else 1.0
    big = [g for g in games if g["visits"] >= ELIGIBLE_BELOW]
    if big:
        bdays = [sum(g["daily_visits"][d] for g in big) for d in range(L)]
        bfirst = sum(bdays[:3]) / 3.0
        blast = sum(bdays[-3:]) / 3.0
        bigr = blast / bfirst if bfirst > 0 else plat
    else:
        bigr = plat
    if bigr < NONE_BIG:
        return "none"
    if bigr > VIRAL_BIG:
        return "viral"
    if plat > NORMAL_PLAT:
        return "normal"
    return "quiet"


def breakout_prob(f, regime):
    """P(breakout) for one game in the given regime; 0 in a none week."""
    if regime == "none":
        return 0.0
    young = 1.0 if f["nz"] <= 4 else 0.0
    cov = min(max(f["cov"], 0.01), 3.0)
    cov2 = min(max(f["cov2"], 0.01), 3.0)
    sess = min(f["sess"], 25.0)
    fav = min(f["fav"], 0.12)
    x = [math.log(cov), math.log(cov2), f["growth"], sess / 10.0,
         fav * 5.0, young, young * sess / 10.0,
         1.0 if f["fav"] < 0.03 else 0.0,
         1.0 if f["sess"] < 6.0 else 0.0]
    z = INTERCEPT[regime]
    for a, b in zip(COEF, x):
        z += a * b
    z = max(-30.0, min(30.0, z))
    p = 1.0 / (1.0 + math.exp(-z))
    return p * p


def tdist(regime):
    """Distribution over the number of breakouts for a regime."""
    if regime == "none":
        return {0: 1.0}
    if regime == "quiet":
        return {t: 1.0 / 3 for t in (2, 3, 4)}
    if regime == "normal":
        return {t: 1.0 / 5 for t in (4, 5, 6, 7, 8)}
    return {t: 1.0 / 8 for t in range(11, 19)}


def best_k(probs, regime):
    """Prefix length 0..10 maximising expected score under tdist."""
    dist = tdist(regime)
    cum = [0.0]
    for i in range(10):
        cum.append(cum[-1] + W[i])
    best = 0
    best_e = dist.get(0, 0.0)
    num = 0.0
    for k in range(1, 11):
        if k > len(probs):
            break
        num += probs[k - 1] * W[k - 1]
        e = 0.0
        for t, pt in dist.items():
            d = cum[max(k, min(t, 10))]
            e += pt * num / d
        if e > best_e:
            best_e = e
            best = k
    return best


def solve(snapshot):
    games = snapshot["games"]
    regime = regime_of(games)
    cands = []
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            continue
        f = game_features(g)
        if f["jump"] >= SPIKE_JUMP:
            continue
        if f["age"] <= FADER_AGE and f["first_nz"] >= FADER_FIRST:
            continue
        p = breakout_prob(f, regime)
        cands.append((p, f["id"]))
    # highest probability first; id breaks ties deterministically
    cands.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in cands]
    k = best_k(probs, regime)
    return {"ranked": [gid for _, gid in cands[:k]]}


def run(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = solve(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(answer, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        src, dst = argv[1], argv[2]
    elif len(argv) == 2:
        src = argv[1]
        if os.path.isdir(src):
            dst = "/output"
        else:
            dst = os.path.join("/output",
                               os.path.basename(src)[:-3] + ".out")
    else:
        src, dst = "/input", "/output"
    if os.path.isdir(src):
        names = sorted(n for n in os.listdir(src) if n.endswith(".in"))
        for name in names:
            run(os.path.join(src, name),
                os.path.join(dst, name[:-3] + ".out"))
    else:
        run(src, dst)


if __name__ == "__main__":
    main(sys.argv)
