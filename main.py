"""Roblox Undervisited Radar — v2 (pure stdlib, Python 3.13).

Pipeline (fitted on the 12 public practice snapshots with standardized-feature
physical Ridge + L2 logistic calibration + expected-hidden-points DP):
  1. Snapshot regime classification: Gaussian Naive Bayes over established-game
     median log-slope (d_plat) and eligible-game upper tail slopes (q95, q98)
     separating none / quiet (2-4) / normal (4-8) / viral (11-18).
  2. Per-game breakout probability:
     - Hard filters (EDA-verified 0% breakout): single-day spikes
       (max_jump >= 2.8 or first_over_med >= 3.0 with >= 5 active days) and
       age > 55.
     - Bucketed physical Ridge regression (new: age <= 5; grow: age >= 6 and
       s_raw - d_plat > 0.03; flat: rest) predicting log 30-day multiplier
       y_mult = log(future_30 / (30 * exp(last_log))), turned into a z-score
       against the remaining gap to 100,000 visits.
     - 7-feature L2-regularized logistic calibration into breakout probability.
  3. Pick-count selection: exact bitmask DP over the top 10 candidates plus a
     Poisson tail for the rest, maximizing expected hidden points across the
     0.2 / 0.4 / 0.6 scoring bars, with a quiet-week cap (k <= 2).

Reads *.in snapshots from /input (or MAKEFUN_INPUT_DIR / CLI arg) and writes
{"ranked": [...]} to /output (or MAKEFUN_OUTPUT_DIR / CLI arg). Deterministic,
no external libraries, no network, no clock.
"""

import json
import math
import os
import sys

WEIGHTS = [1.0 / math.log2(i + 2) for i in range(10)]
CUM_W = [sum(WEIGHTS[:k]) for k in range(11)]
REG_RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
ELIGIBLE_LIMIT = 25000
BREAKOUT_TARGET = 100000.0
QUIET_MAX_K = 2
# pre_ratio is unbounded below for games that launched big and faded hard
# (down to about -5); a linear model extrapolates that into a large spurious
# y_mult boost. Winsorize it so faded launch games are not scored as
# breakout candidates.
PRE_RATIO_LO = -1.5
PRE_RATIO_HI = 1.5

# Fitted on the 12 public practice snapshots (standardized Ridge lam=5,
# 7-dim L2 logistic lam=2, non-filtered eligible games only, 1,356 rows).
# pre_ratio winsorized to [-1.5, 1.5] (see PRE_RATIO_LO/HI).
PARAMS = {
    "reg": {
        "none": [[-0.025495398757030052, 0.04098604925851224, 0.05446988720617313], [0.002, 0.002949595399770752, 0.002]],
        "quiet": [[-0.010658283695399349, 0.09084793784469754, 0.10618166599510799], [0.003843348343109015, 0.010834111205579202, 0.0060879766954106814]],
        "normal": [[-0.0011921576427523454, 0.1430100725162026, 0.16014493118999806], [0.002, 0.008992876852577271, 0.003558793679320327]],
        "viral": [[0.024849482844377917, 0.2078930476479186, 0.23935943983207106], [0.002, 0.004161079456871814, 0.0075434236386077574]],
    },
    "grow": [-1.531611826004172, [3.1372816320723835, -0.2417145471291349, 7.411038234408452, 0.5681606958937051, 0.6660553077711902, -0.01892904733061903, -0.09908030316662554, 0.06869259712566125, 1.7318601911718154, 1.3136393076985615, 0.783029691166559, -0.31525968940251475, 0.4138815908641077], 0.45110591114832066],
    "new": [-0.2368506284641415, [0.7645475160372766, 3.9969221187040724, 0.40528859745581197, 0.1313230464862522, 0.2418352358968928, -0.13874190932294792, -0.46433851663256454, -0.9463629404092626, 3.780920576411933, 0.48621498213304004, 0.02910392126377702], 0.7457676853743398],
    "flat": [0.7780008337403063, [0.16318952830338238, 6.339245099601453, 0.14396470975415965, 0.4420221379942585, -0.39612540226570636, -0.5832485631856376], 0.4961815668534663],
    "cal": [-1.1570348502789052, [1.2672616687097926, 0.02508232282185377, -0.21886284871435746, 0.5995683359899636, 1.1679582367400632, -1.1834416514184471, 0.2899118854540795]],
}


def linreg(ys):
    """Ordinary least squares slope, fitted last value, and Sxx over 0..n-1."""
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


def quantile(values, q):
    """Linear-interpolated quantile over a list of floats."""
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def dot(weights, features):
    return sum(w * x for w, x in zip(weights, features))


def snapshot_stats(games):
    """Platform drift median (established games) and upper-tail slopes (eligible)."""
    est_slopes = []
    elig_slopes = []
    for g in games:
        nz = [float(v) for v in g["daily_visits"] if v > 0]
        if len(nz) < 6:
            continue
        if max(nz[i + 1] / nz[i] for i in range(len(nz) - 1)) >= 3.0:
            continue
        slope, _, _ = linreg([math.log(v) for v in nz])
        if g["visits"] >= ELIGIBLE_LIMIT:
            est_slopes.append(slope)
        else:
            elig_slopes.append(slope)
    if len(est_slopes) < 5 or len(elig_slopes) < 10:
        return {"d_plat": 0.0, "q95": 0.15, "q98": 0.18, "is_small": True}
    return {
        "d_plat": quantile(est_slopes, 0.5),
        "q95": quantile(elig_slopes, 0.95),
        "q98": quantile(elig_slopes, 0.98),
        "is_small": False,
    }


def regime_probs(snap):
    """Posterior probabilities over the four weekly regimes."""
    if snap["is_small"]:
        return {"none": 0.0, "quiet": 0.2, "normal": 0.6, "viral": 0.2}
    x = (snap["d_plat"], snap["q95"], snap["q98"])
    logp = {}
    for reg, (mu, sd) in PARAMS["reg"].items():
        quad = sum(((x[i] - mu[i]) / sd[i]) ** 2 for i in range(3))
        norm = sum(math.log(sd[i]) for i in range(3))
        logp[reg] = -0.5 * quad - norm
    top = max(logp.values())
    exps = {r: math.exp(v - top) for r, v in logp.items()}
    total = sum(exps.values())
    return {r: v / total for r, v in exps.items()}


def game_features(g, snap):
    """All per-game features for one eligible game.

    Pure function of the game record and the snapshot stats; does not depend
    on PARAMS, so the fitting script can import and reuse it.
    """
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
        s_raw, last_log, sxx = linreg(log_nz)
        max_jump = max(nz[i + 1] / nz[i] for i in range(n_nz - 1))
        first_over_med = nz[0] / max(1.0, quantile(nz, 0.5)) if n_nz >= 5 else 1.0
    else:
        s_raw = 0.0
        last_log = math.log(max(1.0, nz[-1])) if n_nz == 1 else 0.0
        sxx = 0.0
        max_jump = 1.0
        first_over_med = 1.0

    is_spike = max_jump >= 2.8 or (first_over_med >= 3.0 and n_nz >= 5)

    d_plat = snap["d_plat"]
    sw = sxx / (sxx + 2.5)
    s_shrunk = sw * s_raw + (1.0 - sw) * d_plat
    s_rel = s_shrunk - d_plat
    s_pos = max(0.0, s_rel)
    s_neg = min(0.0, s_rel)

    sum14 = sum(dv)
    if age > 14:
        avg_pre = max(1.0, (vis - sum14) / (age - 14))
        pre_ratio = math.log(max(1.0, sum14 / max(1, len(dv))) / avg_pre)
    else:
        pre_ratio = 0.0
    pre_ratio = min(PRE_RATIO_HI, max(PRE_RATIO_LO, pre_ratio))

    log_fav_cap = math.log(min(fav_r, 0.095) + 0.005)
    log_sess_cap = math.log(min(sess, 22.0) + 1.0)
    q_fav = (log_fav_cap - math.log(0.015)) / (math.log(0.10) - math.log(0.015))
    q_sess = (log_sess_cap - math.log(4.0)) / (math.log(23.0) - math.log(4.0))
    q_ret = 0.5 * min(1.0, max(-0.3, q_fav)) + 0.5 * min(1.0, max(-0.3, q_sess))

    log_need = math.log(max(1.0, BREAKOUT_TARGET - vis))
    launch_hi = (1.0 if age <= 14 else 0.0) * max(0.0, math.log(dv0 / 1000.0))
    is_age1 = 1.0 if age == 1 else 0.0
    q98 = snap["q98"]

    if age <= 5:
        bucket = "new"
        xv = [
            s_shrunk, s_pos * q_ret, q_ret, log_fav_cap, log_sess_cap,
            math.log(dv0), launch_hi, d_plat, q98, is_age1, float(age),
        ]
    elif (s_raw - d_plat) > 0.03:
        bucket = "grow"
        xv = [
            s_pos, s_raw, s_pos * q_ret, s_pos * log_fav_cap,
            s_pos * log_sess_cap, q_ret, log_fav_cap, log_sess_cap,
            d_plat, q98, launch_hi, pre_ratio, math.log(age + 1.0),
        ]
    else:
        bucket = "flat"
        xv = [s_rel, s_neg, q_ret, d_plat, launch_hi, pre_ratio]

    return {
        "age": age,
        "vis": vis,
        "dv0": dv0,
        "s_raw": s_raw,
        "s_shrunk": s_shrunk,
        "s_rel": s_rel,
        "s_pos": s_pos,
        "s_neg": s_neg,
        "q_ret": q_ret,
        "log_fav_cap": log_fav_cap,
        "log_sess_cap": log_sess_cap,
        "launch_hi": launch_hi,
        "pre_ratio": pre_ratio,
        "d_plat": d_plat,
        "q98": q98,
        "is_age1": is_age1,
        "last_log": last_log,
        "log_need": log_need,
        "is_spike": is_spike,
        "bucket": bucket,
        "xv": xv,
        "is_new": 1.0 if bucket == "new" else 0.0,
        "is_flat": 1.0 if bucket == "flat" else 0.0,
    }


def score_game(g, snap):
    """Calibrated breakout probability for one eligible game."""
    f = game_features(g, snap)
    if f["is_spike"] or f["age"] > 55:
        return 1e-5

    bias, coef, sig = PARAMS[f["bucket"]]
    y_mult = bias + dot(coef, f["xv"])
    z_score = (math.log(30.0) + f["last_log"] + y_mult - f["log_need"]) / sig

    cal_b, cal_c = PARAMS["cal"]
    zf = [
        z_score,
        f["is_new"],
        f["is_flat"],
        f["is_age1"],
        f["q_ret"],
        f["launch_hi"],
        f["d_plat"],
    ]
    logit = max(-30.0, min(30.0, cal_b + dot(cal_c, zf)))
    return 1.0 / (1.0 + math.exp(-logit))


def choose_picks(cands, probs, reg_p):
    """Select top-k prefix maximizing expected hidden points (quiet capped at 2)."""
    if reg_p["none"] > 0.5 or not cands:
        return []

    order = sorted(range(len(cands)), key=lambda i: (-probs[i], cands[i]["id"]))
    top_ids = [cands[i]["id"] for i in order[:10]]
    p = [min(1.0 - 1e-6, max(1e-6, probs[i])) for i in order[:10]]
    rest_mean = sum(probs[i] for i in order[10:])
    K = len(top_ids)
    max_k = min(K, QUIET_MAX_K) if reg_p["quiet"] > 0.5 else K

    n_masks = 1 << K
    mask_prob = [0.0] * n_masks
    hits = [0] * n_masks
    cum_gain = [[0.0] * K for _ in range(n_masks)]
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
            cum_gain[m][j] = g
        mask_prob[m] = pr
        hits[m] = h

    p_non_none = max(1e-9, 1.0 - reg_p["none"])
    rm = max(0.05, rest_mean)
    pois = [math.exp(-rm) * (rm ** r) / math.factorial(r) for r in range(13)]
    ps = sum(pois)
    pois = [v / ps for v in pois]

    best_k = 0
    best_val = reg_p["none"] * 5.0
    for k in range(1, max_k + 1):
        val_nn = 0.0
        for reg, (lo, hi) in REG_RANGE.items():
            rw = reg_p[reg] / p_non_none
            if rw < 1e-4:
                continue
            if lo >= 10:
                den = CUM_W[10]
                ev = 0.0
                for m in range(n_masks):
                    sc = cum_gain[m][k - 1] / den
                    pts = (
                        (1.0 if sc >= 0.2 - 1e-9 else 0.0)
                        + (1.0 if sc >= 0.4 - 1e-9 else 0.0)
                        + (1.0 if sc >= 0.6 - 1e-9 else 0.0)
                    )
                    ev += mask_prob[m] * pts
                val_nn += rw * ev * 2.0
            else:
                ev_reg = 0.0
                for r, pr_r in enumerate(pois):
                    if pr_r < 1e-5:
                        continue
                    ev_r = 0.0
                    for m in range(n_masks):
                        mt = min(hi, max(lo, hits[m] + r))
                        sc = cum_gain[m][k - 1] / CUM_W[max(k, min(mt, 10))]
                        pts = (
                            (1.0 if sc >= 0.2 - 1e-9 else 0.0)
                            + (1.0 if sc >= 0.4 - 1e-9 else 0.0)
                            + (1.0 if sc >= 0.6 - 1e-9 else 0.0)
                        )
                        ev_r += mask_prob[m] * pts
                    ev_reg += pr_r * ev_r * 2.0
                val_nn += rw * ev_reg
        total_val = (1.0 - reg_p["none"]) * val_nn
        if total_val > best_val:
            best_val = total_val
            best_k = k

    return top_ids[:best_k]


def solve_snapshot(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []
    snap = snapshot_stats(games)
    reg_p = regime_probs(snap)
    cands = [g for g in games if g["visits"] < ELIGIBLE_LIMIT]
    probs = [score_game(g, snap) for g in cands]
    return choose_picks(cands, probs, reg_p)


def run_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = solve_snapshot(snapshot)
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
                run_file(
                    os.path.join(src, name),
                    os.path.join(dst, name[:-3] + ".out"),
                )
    else:
        run_file(src, dst)


if __name__ == "__main__":
    main(sys.argv)
