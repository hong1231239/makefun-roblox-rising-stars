"""Undervisited Radar v2: rank the next Roblox breakout.

How it works (fitted on the 12 public practice snapshots):
  1. Regime: a Gaussian naive-Bayes classifier over the platform drift
     median (established games) and the upper-tail growth slopes of
     eligible games sorts the week into none / quiet / normal / viral.
  2. Per game: a bucketed physical Ridge model (new / grow / flat) predicts
     the log 30-day visit multiplier; that becomes a z-score against the
     remaining gap to 100k visits, and a small L2 logistic model calibrates
     it into a breakout probability. Single-day spikers and games older
     than 55 days are hard-filtered (they never break out in the data).
  3. Pick count: an exact bitmask DP over the top 10 candidates plus a
     Poisson tail for the rest picks the k that maximizes expected hidden
     points across the 0.2 / 0.4 / 0.6 bars; quiet weeks cap k at 2.

Reads a snapshot from /input (or argv / env) and writes {"ranked": [...]}
to /output. Pure standard library, deterministic, no network, no clock.
"""

import json
import math
import os
import sys

ELIGIBLE_LIMIT = 25000
BREAKOUT_TARGET = 100000.0
QUIET_MAX_K = 2
REG_RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
WEIGHTS = [1.0 / math.log2(i + 2) for i in range(10)]
CUM_W = [sum(WEIGHTS[:k]) for k in range(11)]

# Fitted on the 12 practice snapshots (standardized Ridge lam=15 per bucket,
# 7-dim L2 logistic calibration lam=2, both on non-filtered eligible games).
PARAMS = {
    "reg": {
        "none": [[-0.025495, 0.040986, 0.05447], [0.004, 0.012, 0.012]],
        "quiet": [[-0.010658, 0.090848, 0.106182], [0.004, 0.012, 0.012]],
        "normal": [[-0.001192, 0.14301, 0.160145], [0.004, 0.012, 0.012]],
        "viral": [[0.024849, 0.207893, 0.239359], [0.004, 0.012, 0.012]],
    },
    "grow": [-0.7981412668034932,
             [1.6761708370369435, 0.8198262395206242, 5.8534357817694005,
              0.2746496299575213, 1.0402151918092166, 0.09804186830676359,
              0.0016133670707628811, 0.08425364615845282, 4.138250514246901,
              1.2320551476087385, 1.8697820807802412, 0.04638165969968337,
              0.05236072890752128],
             0.4688626380696982],
    "new": [0.0501712427247258,
            [1.6118625142516232, 3.5374278798371597, 0.41694856453362616,
             0.1472841879026246, 0.23822262693381036, -0.14465310945309962,
             -0.552247806179577, 2.741750420730637, 2.7828798347198647,
             0.46015936629608745, -0.031252352143312206],
            0.8080556786355485],
    "flat": [0.004410600216982641,
            [3.24586642880534, 5.5421850739726155, 0.23459774845365663,
             8.741315922583285, -0.1653726247539284, -0.04593527257642898],
            0.5123861045135513],
    "cal": [-0.5751609067777524,
            [1.2493336363499177, -0.30558168597245106, 0.5127621673970344,
             0.4822427178693784, 0.9135105632522301, -1.0045966911967503,
             0.2276394112118264]],
}


def ols(ys):
    """OLS slope, fitted last value and Sxx for values over 0..n-1."""
    n = len(ys)
    if n < 2:
        return 0.0, (ys[-1] if n else 0.0), 0.0
    xm = (n - 1) * 0.5
    ym = sum(ys) / n
    sxx = sum((i - xm) ** 2 for i in range(n))
    if sxx <= 0.0:
        return 0.0, ym, 0.0
    slope = sum((i - xm) * (ys[i] - ym) for i in range(n)) / sxx
    return slope, ym + slope * (n - 1 - xm), sxx


def quantile(vals, q):
    """Linear-interpolated quantile of a list of floats."""
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def snapshot_features(games):
    """Platform drift median and eligible-game upper-tail slopes."""
    established = []
    eligible = []
    for g in games:
        nz = [float(v) for v in g["daily_visits"] if v > 0]
        if len(nz) < 6:
            continue
        if max(nz[i + 1] / nz[i] for i in range(len(nz) - 1)) >= 3.0:
            continue
        slope, _, _ = ols([math.log(v) for v in nz])
        if g["visits"] >= ELIGIBLE_LIMIT:
            established.append(slope)
        else:
            eligible.append(slope)
    if len(established) < 5 or len(eligible) < 10:
        return {"d_plat": 0.0, "q95": 0.15, "q98": 0.18, "is_small": True}
    return {
        "d_plat": quantile(established, 0.5),
        "q95": quantile(eligible, 0.95),
        "q98": quantile(eligible, 0.98),
        "is_small": False,
    }


def regime_posterior(stats):
    """Posterior over the four weekly regimes."""
    if stats["is_small"]:
        return {"none": 0.0, "quiet": 0.2, "normal": 0.6, "viral": 0.2}
    x = (stats["d_plat"], stats["q95"], stats["q98"])
    logp = {}
    for reg, (mu, sd) in PARAMS["reg"].items():
        quad = sum(((x[i] - mu[i]) / sd[i]) ** 2 for i in range(3))
        norm = sum(math.log(sd[i]) for i in range(3))
        logp[reg] = -0.5 * quad - norm
    top = max(logp.values())
    exps = {r: math.exp(v - top) for r, v in logp.items()}
    total = sum(exps.values())
    return {r: v / total for r, v in exps.items()}


def game_probability(g, stats):
    """Calibrated breakout probability for one eligible game."""
    dv = [float(v) for v in g["daily_visits"]]
    nz = [v for v in dv if v > 0.0]
    n_nz = len(nz)
    age = int(g["days_since_release"])
    vis = float(g["visits"])
    fav_r = g["favorites"] / max(1.0, vis)
    sess = float(g["avg_session_min"])
    dv0 = nz[0] if n_nz > 0 else 1.0
    if n_nz >= 2:
        log_nz = [math.log(v) for v in nz]
        s_raw, last_log, sxx = ols(log_nz)
        max_jump = max(nz[i + 1] / nz[i] for i in range(n_nz - 1))
        first_over_med = nz[0] / max(1.0, quantile(nz, 0.5)) if n_nz >= 5 else 1.0
    else:
        s_raw = 0.0
        last_log = math.log(max(1.0, nz[-1])) if n_nz == 1 else 0.0
        sxx = 0.0
        max_jump = 1.0
        first_over_med = 1.0
    # Hard filters: spikes and old launches never break out in the data.
    if max_jump >= 2.8 or (first_over_med >= 3.0 and n_nz >= 5) or age > 55:
        return 1e-5
    d_plat = stats["d_plat"]
    shrink = sxx / (sxx + 2.5)
    s_shrunk = shrink * s_raw + (1.0 - shrink) * d_plat
    s_rel = s_shrunk - d_plat
    s_pos = max(0.0, s_rel)
    s_neg = min(0.0, s_rel)
    sum14 = sum(dv)
    if age > 14:
        avg_pre = max(1.0, (vis - sum14) / (age - 14))
        pre_ratio = math.log(max(1.0, sum14 / max(1, len(dv))) / avg_pre)
    else:
        pre_ratio = 0.0
    log_fav_cap = math.log(min(fav_r, 0.095) + 0.005)
    log_sess_cap = math.log(min(sess, 22.0) + 1.0)
    q_fav = (log_fav_cap - math.log(0.015)) / (math.log(0.10) - math.log(0.015))
    q_sess = (log_sess_cap - math.log(4.0)) / (math.log(23.0) - math.log(4.0))
    q_ret = 0.5 * min(1.0, max(-0.3, q_fav)) + 0.5 * min(1.0, max(-0.3, q_sess))
    log_need = math.log(max(1.0, BREAKOUT_TARGET - vis))
    launch_hi = (1.0 if age <= 14 else 0.0) * max(0.0, math.log(dv0 / 1000.0))
    is_age1 = 1.0 if age == 1 else 0.0
    q98 = stats["q98"]
    if age <= 5:
        bucket = "new"
        xv = [s_shrunk, s_pos * q_ret, q_ret, log_fav_cap, log_sess_cap,
              math.log(dv0), launch_hi, d_plat, q98, is_age1, float(age)]
    elif (s_raw - d_plat) > 0.03:
        bucket = "grow"
        xv = [s_pos, s_raw, s_pos * q_ret, s_pos * log_fav_cap,
              s_pos * log_sess_cap, q_ret, log_fav_cap, log_sess_cap,
              d_plat, q98, launch_hi, pre_ratio, math.log(age + 1.0)]
    else:
        bucket = "flat"
        xv = [s_rel, s_neg, q_ret, d_plat, launch_hi, pre_ratio]
    bias, coef, sig = PARAMS[bucket]
    y_mult = bias + dot(coef, xv)
    z = (math.log(30.0) + last_log + y_mult - log_need) / sig
    cal_b, cal_c = PARAMS["cal"]
    zf = [z, 1.0 if bucket == "new" else 0.0, 1.0 if bucket == "flat" else 0.0,
          is_age1, q_ret, launch_hi, d_plat]
    logit = max(-30.0, min(30.0, cal_b + dot(cal_c, zf)))
    return 1.0 / (1.0 + math.exp(-logit))


def _bars(score):
    """How many of the 0.2 / 0.4 / 0.6 bars a score clears."""
    return ((1.0 if score >= 0.2 - 1e-9 else 0.0)
            + (1.0 if score >= 0.4 - 1e-9 else 0.0)
            + (1.0 if score >= 0.6 - 1e-9 else 0.0))


def pick_count(cands, probs, reg_p):
    """Choose k (how many of the top-ranked to list) by expected points."""
    if reg_p["none"] > 0.5 or not cands:
        return []
    order = sorted(range(len(cands)), key=lambda i: (-probs[i], cands[i]["id"]))
    top_ids = [cands[i]["id"] for i in order[:10]]
    p = [min(1.0 - 1e-6, max(1e-6, probs[i])) for i in order[:10]]
    rest_mean = sum(probs[i] for i in order[10:])
    K = len(top_ids)
    max_k = min(K, QUIET_MAX_K) if reg_p["quiet"] > 0.5 else K
    # Enumerate every breakout subset of the top K: its probability, its
    # hit count, and the cumulative rank-weight gained by each prefix.
    n_masks = 1 << K
    mask_prob = [0.0] * n_masks
    hits = [0] * n_masks
    gain = [[0.0] * K for _ in range(n_masks)]
    for m in range(n_masks):
        pr = 1.0
        h = 0
        g = 0.0
        for j in range(K):
            if (m >> j) & 1:
                pr *= p[j]
                h += 1
                g += WEIGHTS[j]
            else:
                pr *= 1.0 - p[j]
            gain[m][j] = g
        mask_prob[m] = pr
        hits[m] = h
    # Poisson tail for breakouts among the candidates past the top 10.
    p_non_none = max(1e-9, 1.0 - reg_p["none"])
    rm = max(0.05, rest_mean)
    pois = [math.exp(-rm) * (rm ** r) / math.factorial(r) for r in range(13)]
    ps = sum(pois)
    pois = [v / ps for v in pois]
    # Empty list scores 5 points exactly when the week is a none week.
    best_k = 0
    best_val = reg_p["none"] * 5.0
    for k in range(1, max_k + 1):
        val_nn = 0.0
        for reg, (lo, hi) in REG_RANGE.items():
            rw = reg_p[reg] / p_non_none
            if rw < 1e-4:
                continue
            if lo >= 10:
                # Viral: total breakouts always exceed 10, so the
                # denominator is fixed at CUM_W[10] and no tail is needed.
                den = CUM_W[10]
                ev = 0.0
                for m in range(n_masks):
                    ev += mask_prob[m] * _bars(gain[m][k - 1] / den)
                val_nn += rw * ev * 2.0
            else:
                ev_reg = 0.0
                for r, pr_r in enumerate(pois):
                    if pr_r < 1e-5:
                        continue
                    ev_r = 0.0
                    for m in range(n_masks):
                        total = min(hi, max(lo, hits[m] + r))
                        den = CUM_W[max(k, min(total, 10))]
                        ev_r += mask_prob[m] * _bars(gain[m][k - 1] / den)
                    ev_reg += pr_r * ev_r * 2.0
                val_nn += rw * ev_reg
        total_val = (1.0 - reg_p["none"]) * val_nn
        if total_val > best_val:
            best_val = total_val
            best_k = k
    return top_ids[:best_k]


def solve(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []
    stats = snapshot_features(games)
    reg_p = regime_posterior(stats)
    cands = [g for g in games if g["visits"] < ELIGIBLE_LIMIT]
    probs = [game_probability(g, stats) for g in cands]
    return pick_count(cands, probs, reg_p)


def run_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = solve(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh, separators=(",", ":"))
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        src, dst = argv[1], argv[2]
    elif len(argv) == 2:
        src = argv[1]
        dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        if not os.path.isdir(src):
            dst = os.path.join(dst, os.path.basename(src)[:-3] + ".out")
    else:
        src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(src):
        os.makedirs(dst, exist_ok=True)
        for name in sorted(os.listdir(src)):
            if name.endswith(".in"):
                run_file(os.path.join(src, name),
                         os.path.join(dst, name[:-3] + ".out"))
    else:
        run_file(src, dst)


if __name__ == "__main__":
    main(sys.argv)
