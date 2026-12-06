"""Roblox Undervisited Radar v3.

Reads one snapshot (JSON) and writes a ranked list of at most 10 eligible
game ids most likely to pass 100,000 visits within the next 30 days.

Pipeline (own implementation):
  snapshot regime classification by Gaussian Naive Bayes on
  (d_plat, q95, q98) -> bucketed standardized Ridge predicting the log
  30-day multiplier -> 7-dim L2 logistic calibration -> bitmask DP +
  Poisson tail for k-selection, with a quiet-week cap.
Buckets: new (age<=5), grow (age>=6 and slope above platform), flat (rest).
Hard filters (verified zero-breakout patterns) exclude spike / old games.
v3 work: trajectory-shape features (quadratic acceleration, drawdown,
linear-fit residual RMS), a heteroscedastic sigma_eff for the grow bucket,
and a standardized logistic calibration were implemented and ablated
against the baseline; all three were rejected on the dev/LOSO/3-fold
numbers (each cost one weak case), so the adopted weights use the
baseline feature dims only.  The adopted improvement over the 0.8136
baseline is the k-selection objective: the DP maximizes the expected
rank-weighted score itself (smooth in the modelled probabilities) instead
of a count of pass bars, with the empty list worth reg_p["none"].

Pure Python 3 stdlib, deterministic, no network, no names/creators/ids/
dates used as features.
"""

import json
import math
import os
import sys

ELIGIBLE_LIMIT = 25000
BREAKOUT_TARGET = 100000.0
QUIET_MAX_K = 2
REG_RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
REGIMES = ("none", "quiet", "normal", "viral")
REG_FALLBACK = {"none": 0.0, "quiet": 0.2, "normal": 0.6, "viral": 0.2}
WEIGHTS = [1.0 / math.log2(i + 2) for i in range(10)]
CUM_W = [0.0]
for _w in WEIGHTS:
    CUM_W.append(CUM_W[-1] + _w)

# Fitted parameters (fitted 2026-12-06 from the 12 practice snapshots;
# see work-v6/fit.py).  reg: per regime [mean(3), std(3)] of
# (d_plat, q95, q98), with a 0.005 floor on the stds.
# ridge: per bucket {"b": bias, "w": coefficients (original feature scale),
#   "s": residual sigma, "s0": sigma0, "a": alpha} where grow uses
#   sigma_eff = sqrt(s0^2 + a * resid_rms^2); other buckets use "s".
# cal: [bias, 7 coefficients] for the calibration logistic.
PARAMS = {
    "reg": {
        "none": [[-0.025495398757030052, 0.04098604925851224, 0.05446988720617313], [0.005, 0.005, 0.005]],
        "quiet": [[-0.010658283695399349, 0.09084793784469754, 0.10618166599510798], [0.005, 0.013269022135119274, 0.00745621823485575]],
        "normal": [[-0.0011921576427523454, 0.1430100725162026, 0.16014493118999806], [0.005, 0.011013979804250148, 0.005]],
        "viral": [[0.024849482844377917, 0.2078930476479186, 0.239359439832071], [0.005, 0.005096260724256668, 0.00923876941411893]],
    },
    "ridge": {
        # Fitted 2026-12-06 from the 12 practice snapshots (standardized
        # Ridge, lam_r=15).  The ablation (steps 1-3) rejected the
        # trajectory-shape dims, so grow/flat keep baseline-only weights
        # (13 / 6 dims); the extra trajectory dims in ridge_features are
        # unused by these coefficient lists.
        "new": {"b": -0.03818605241390677, "w": [1.8420501025628553, 3.606386615416492, 0.4205237447502019, 0.134992899881788, 0.25202502325265896, -0.14727848556449188, -0.5591007350696565, 2.544614874265096, 2.778014202613315, 0.4783990051892063, -0.019743308050514108], "s": 0.8080407801098347, "s0": 0.8080407801098347, "a": 0.0},
        "grow": {"b": -1.012338851150143, "w": [1.7719098013642807, 0.7735717713740067, 5.677551087335896, 0.19655844377977433, 1.0533536270089696, 0.09683912693373842, -0.03439809359294369, 0.11417957977753669, 2.9864206297008686, 1.37867269606226, 0.5418090564583992, 0.047145728848883774, 0.05017179568329483], "s": 0.5010352402897208, "s0": 0.5010352402897208, "a": 0.0},
        "flat": {"b": 0.00985097450139244, "w": [3.2816408542336846, 5.665637958027022, 0.21443844889851219, 8.800185585711004, -0.15446749281028346, -0.023934080708394787], "s": 0.5272944887397518, "s0": 0.5272944887397518, "a": 0.0},
    },
    "cal": [-0.6680038326913839, 1.2568092673354558, -0.2389924672324317, 0.4823094916865411, 0.49327757550839085, 0.9499208126417543, -1.027160300485038, 0.2332480225815511],
}


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _quantile(xs, q):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _log_slope(dv):
    """Linear slope of log daily visits vs day index, non-zero days only.

    Returns (slope, sxx, n_nonzero)."""
    idx = [i for i, v in enumerate(dv) if v > 0]
    n = len(idx)
    if n < 2:
        return (0.0, 0.0, n)
    ts = [float(i) for i in idx]
    ys = [math.log(dv[i]) for i in idx]
    tbar = sum(ts) / n
    ybar = sum(ys) / n
    sxx = sum((t - tbar) ** 2 for t in ts)
    sxy = sum((t - tbar) * (y - ybar) for t, y in zip(ts, ys))
    slope = sxy / sxx if sxx > 0.0 else 0.0
    return (slope, sxx, n)


def _has_spike(dv):
    """True if any adjacent-day ratio is >= 3.0 (a one-day spike)."""
    for a, b in zip(dv, dv[1:]):
        if a > 0 and b >= 3.0 * a:
            return True
    return False


def _traj(dv):
    """Trajectory-shape features from the log-visit series.

    Returns (s_accel, drawdown, resid_rms):
      s_accel: coefficient of the quadratic basis in centered time after
        projecting it orthogonal to the constant and linear bases
        (Gram-Schmidt), so it measures curvature independent of slope.
      drawdown: max peak-to-trough decline of log visits over the window.
      resid_rms: RMS of residuals of the linear log-visit fit.
    All computed on non-zero days only; 0 when too few non-zero days.
    """
    idx = [i for i, v in enumerate(dv) if v > 0]
    n = len(idx)
    if n < 2:
        return (0.0, 0.0, 0.0)
    ts = [float(i) for i in idx]
    ys = [math.log(dv[i]) for i in idx]
    tbar = sum(ts) / n
    ybar = sum(ys) / n
    sxx = sum((t - tbar) ** 2 for t in ts)
    sxy = sum((t - tbar) * (y - ybar) for t, y in zip(ts, ys))
    b = sxy / sxx if sxx > 0.0 else 0.0
    a = ybar - b * tbar
    resid = [y - (a + b * t) for t, y in zip(ts, ys)]
    rms = math.sqrt(sum(r * r for r in resid) / n)
    # Quadratic curvature, orthogonalized to constant + linear.
    tc = [t - tbar for t in ts]
    b2 = [t * t for t in tc]
    m_b2 = sum(b2) / n
    s_tt = sum(t * t for t in tc)
    s_tb2 = sum(t * bb for t, bb in zip(tc, b2))
    coef = s_tb2 / s_tt if s_tt > 0.0 else 0.0
    b2o = [bb - m_b2 - coef * t for bb, t in zip(b2, tc)]
    denom = sum(v * v for v in b2o)
    if denom <= 0.0:
        accel = 0.0
    else:
        accel = sum(v * y for v, y in zip(b2o, ys)) / denom
    # Drawdown in log terms, running peak over the window in time order.
    peak = ys[0]
    dd = 0.0
    for y in ys[1:]:
        if y > peak:
            peak = y
        elif peak - y > dd:
            dd = peak - y
    return (accel, dd, rms)


def snapshot_stats(games):
    """Platform stats: (d_plat, q95, q98, n_established, n_candidates).

    d_plat is the median log-slope of established games (visits >= 25000);
    q95/q98 are quantiles of the log-slopes of candidate games.  Games
    with a one-day spike (adjacent ratio >= 3.0) or fewer than 6 non-zero
    days are left out of the slope statistics.
    """
    est_slopes = []
    cand_slopes = []
    n_est = 0
    n_cand = 0
    for g in games:
        dv = g["daily_visits"]
        if g["visits"] >= ELIGIBLE_LIMIT:
            n_est += 1
        else:
            n_cand += 1
        slope, _sxx, n_nz = _log_slope(dv)
        if n_nz < 6:
            continue
        if _has_spike(dv):
            continue
        if g["visits"] >= ELIGIBLE_LIMIT:
            est_slopes.append(slope)
        else:
            cand_slopes.append(slope)
    d_plat = _median(est_slopes) if est_slopes else 0.0
    q95 = _quantile(cand_slopes, 0.95) if cand_slopes else 0.0
    q98 = _quantile(cand_slopes, 0.98) if cand_slopes else 0.0
    return (d_plat, q95, q98, n_est, n_cand)


def regime_probs(d_plat, q95, q98, n_est, n_cand, params):
    """Gaussian Naive Bayes over (d_plat, q95, q98); uniform prior."""
    if n_est < 5 or n_cand < 10:
        return dict(REG_FALLBACK)
    x = (d_plat, q95, q98)
    lls = {}
    for r in REGIMES:
        mu, sd = params["reg"][r]
        ll = 0.0
        for j in range(3):
            s = sd[j] if sd[j] > 1e-6 else 1e-6
            z = (x[j] - mu[j]) / s
            ll += -0.5 * z * z - math.log(s)
        lls[r] = ll
    m = max(lls.values())
    tot = sum(math.exp(v - m) for v in lls.values())
    return {r: math.exp(lls[r] - m) / tot for r in REGIMES}


def game_features(g, d_plat, q98):
    """All per-game features (shared + trajectory shape)."""
    dv = g["daily_visits"]
    age = g["days_since_release"]
    vis = g["visits"]
    fav = g["favorites"]
    sess = g["avg_session_min"]
    s_raw, sxx, n_nz = _log_slope(dv)
    w = sxx / (sxx + 2.5) if sxx > 0.0 else 0.0
    s_shrunk = w * s_raw + (1.0 - w) * d_plat
    s_rel = s_shrunk - d_plat
    # One-day jump and first-day-over-median (hard-filter inputs).
    max_jump = 0.0
    for a, b in zip(dv, dv[1:]):
        if a > 0:
            r = b / a
            if r > max_jump:
                max_jump = r
    nz_vals = [v for v in dv if v > 0]
    dv0 = nz_vals[0] if nz_vals else 0
    med = _median(nz_vals) if nz_vals else 0.0
    first_over_med = (dv0 / med) if med > 0.0 else 0.0
    # Quality quantile from favorites ratio and session length.
    fav_r = (fav / vis) if vis > 0 else 0.0
    log_fav_cap = math.log(min(fav_r, 0.095) + 0.005)
    log_sess_cap = math.log(min(sess, 22.0) + 1.0)
    q_fav = (log_fav_cap - math.log(0.015)) / (math.log(0.10) - math.log(0.015))
    q_sess = (log_sess_cap - math.log(4.0)) / (math.log(23.0) - math.log(4.0))
    q_ret = (q_fav + q_sess) / 2.0
    if q_ret < -0.3:
        q_ret = -0.3
    elif q_ret > 1.0:
        q_ret = 1.0
    # Launch strength and pre-window ratio.
    if age <= 14:
        launch_hi = max(0.0, math.log(dv0 / 1000.0)) if dv0 > 0 else 0.0
    else:
        launch_hi = 0.0
    sum14 = sum(dv)
    if age > 14:
        avg_pre = max(1.0, (vis - sum14) / (age - 14))
        pre_ratio = math.log(max(1.0, sum14 / len(dv)) / avg_pre)
    else:
        pre_ratio = 0.0
    s_accel, drawdown, resid_rms = _traj(dv)
    last_log = math.log(max(1, dv[-1])) if dv else 0.0
    return {
        "age": age,
        "vis": vis,
        "s_raw": s_raw,
        "sxx": sxx,
        "n_nz": n_nz,
        "s_shrunk": s_shrunk,
        "s_rel": s_rel,
        "s_pos": max(0.0, s_rel),
        "s_neg": min(0.0, s_rel),
        "q_ret": q_ret,
        "log_fav_cap": log_fav_cap,
        "log_sess_cap": log_sess_cap,
        "launch_hi": launch_hi,
        "pre_ratio": pre_ratio,
        "d_plat": d_plat,
        "q98": q98,
        "is_age1": 1.0 if age == 1 else 0.0,
        "dv0": dv0,
        "max_jump": max_jump,
        "first_over_med": first_over_med,
        "s_accel": s_accel,
        "drawdown": drawdown,
        "resid_rms": resid_rms,
        "last_log": last_log,
        "log_need": math.log(max(1.0, BREAKOUT_TARGET - vis)),
    }


def bucket_of(age, s_raw, d_plat):
    if age <= 5:
        return "new"
    if s_raw - d_plat > 0.03:
        return "grow"
    return "flat"


def hard_filtered(f):
    """Zero-breakout patterns verified in EDA: spike, faded launch, old."""
    if f["age"] > 55:
        return True
    if f["max_jump"] >= 2.8:
        return True
    if f["first_over_med"] >= 3.0 and f["n_nz"] >= 5:
        return True
    return False


def ridge_features(bkt, f):
    """Bucket feature vector. Baseline dims first, v3 trajectory dims
    appended; the stored coefficient list may be shorter (baseline-only),
    in which case only its leading dims are used."""
    if bkt == "new":
        return [
            f["s_shrunk"],
            f["s_pos"] * f["q_ret"],
            f["q_ret"],
            f["log_fav_cap"],
            f["log_sess_cap"],
            math.log(max(1.0, float(f["dv0"]))),
            f["launch_hi"],
            f["d_plat"],
            f["q98"],
            f["is_age1"],
            float(f["age"]),
        ]
    if bkt == "grow":
        return [
            f["s_pos"],
            f["s_raw"],
            f["s_pos"] * f["q_ret"],
            f["s_pos"] * f["log_fav_cap"],
            f["s_pos"] * f["log_sess_cap"],
            f["q_ret"],
            f["log_fav_cap"],
            f["log_sess_cap"],
            f["d_plat"],
            f["q98"],
            f["launch_hi"],
            f["pre_ratio"],
            math.log(f["age"] + 1.0),
            f["drawdown"],
            f["resid_rms"],
            f["s_accel"],
        ]
    return [
        f["s_rel"],
        f["s_neg"],
        f["q_ret"],
        f["d_plat"],
        f["launch_hi"],
        f["pre_ratio"],
        f["s_accel"],
        f["resid_rms"],
    ]


def predict_prob(f, d_plat, params):
    """Breakout probability for one eligible, non-filtered game."""
    bkt = bucket_of(f["age"], f["s_raw"], d_plat)
    xf = ridge_features(bkt, f)
    r = params["ridge"][bkt]
    w = r["w"]
    y_mult = r["b"]
    for wi, xi in zip(w, xf):
        y_mult += wi * xi
    if bkt == "grow":
        sigma_eff = math.sqrt(r["s0"] * r["s0"] + r["a"] * f["resid_rms"] ** 2)
    else:
        sigma_eff = r["s"]
    if sigma_eff <= 0.0:
        sigma_eff = 1.0
    z = (math.log(30.0) + f["last_log"] + y_mult - f["log_need"]) / sigma_eff
    xc = [
        z,
        1.0 if bkt == "new" else 0.0,
        1.0 if bkt == "flat" else 0.0,
        f["is_age1"],
        f["q_ret"],
        f["launch_hi"],
        d_plat,
    ]
    cal = params["cal"]
    s = cal[0]
    for ci, xi in zip(cal[1:], xc):
        s += ci * xi
    if s >= 0.0:
        return 1.0 / (1.0 + math.exp(-s))
    e = math.exp(s)
    return e / (1.0 + e)


def _poisson_pmf(mean, kmax=12):
    if mean <= 0.0:
        return [1.0] + [0.0] * kmax
    pmf = [math.exp(-mean)]
    for h in range(1, kmax + 1):
        pmf.append(pmf[-1] * mean / h)
    tot = sum(pmf)
    return [p / tot for p in pmf]


def choose_k(cands, reg_p):
    """Pick how many top-ranked candidates to output.

    Exact bitmask enumeration over the top 10 candidates plus a Poisson
    tail for the rest; the value of a list is its expected score (the
    rank-weighted score of the picks, averaged over the hit combinations,
    the Poisson tail for unpicked candidates, and the regimes).  The empty
    list is worth reg_p["none"] (it scores 1 exactly on a none week, 0
    otherwise), so a list is output only when its expected score beats
    that.  Using the expected score itself (rather than a count of pass
    bars) keeps the choice smooth in the modelled probabilities instead
    of jumping at the 0.2/0.4/0.6 thresholds.
    """
    n = len(cands)
    if n == 0 or reg_p["none"] > 0.5:
        return []
    k_top = min(10, n)
    max_k = k_top
    if reg_p["quiet"] > 0.5:
        max_k = min(max_k, QUIET_MAX_K)
    probs = [p for p, _ in cands[:k_top]]
    rest_mean = sum(p for p, _ in cands[k_top:])
    ncombo = 1 << k_top
    combo_prob = []
    combo_pop = []
    combo_gain = []
    for mask in range(ncombo):
        pr = 1.0
        pop = 0
        gains = [0.0] * (k_top + 1)
        g = 0.0
        for i in range(k_top):
            if (mask >> i) & 1:
                pr *= probs[i]
                pop += 1
                g += WEIGHTS[i]
            gains[i + 1] = g
        combo_prob.append(pr)
        combo_pop.append(pop)
        combo_gain.append(gains)
    pmf = _poisson_pmf(rest_mean)
    best_val = reg_p["none"]
    best_k = 0
    for k in range(1, max_k + 1):
        val = 0.0
        for ci in range(ncombo):
            pc = combo_prob[ci]
            if pc <= 0.0:
                continue
            gain = combo_gain[ci][k]
            if gain <= 0.0:
                continue
            pop = combo_pop[ci]
            for h in range(13):
                ph = pmf[h]
                if ph <= 0.0:
                    continue
                mt = pop + h
                w = pc * ph
                for r in ("quiet", "normal", "viral"):
                    rp = reg_p[r]
                    if rp <= 0.0:
                        continue
                    if r == "viral":
                        denom = CUM_W[10]
                    else:
                        m = mt if mt < 10 else 10
                        denom = CUM_W[k if k > m else m]
                    val += rp * w * (gain / denom)
        if val > best_val:
            best_val = val
            best_k = k
    return [gid for _, gid in cands[:best_k]]


def rank_snapshot(data, params=None):
    """Ranked list of game ids for one snapshot dict."""
    params = params or PARAMS
    games = data["games"]
    d_plat, q95, q98, n_est, n_cand = snapshot_stats(games)
    reg_p = regime_probs(d_plat, q95, q98, n_est, n_cand, params)
    cands = []
    for g in games:
        if g["visits"] >= ELIGIBLE_LIMIT:
            continue
        f = game_features(g, d_plat, q98)
        if hard_filtered(f):
            continue
        cands.append((predict_prob(f, d_plat, params), g["id"]))
    cands.sort(key=lambda t: (-t[0], t[1]))
    return choose_k(cands, reg_p)


def main(argv):
    if len(argv) >= 3:
        inp, outp = argv[1], argv[2]
    else:
        names = sorted(fn for fn in os.listdir("/input") if fn.endswith(".in"))
        if not names:
            raise SystemExit("no input found under /input")
        inp = os.path.join("/input", names[0])
        outp = os.path.join("/output", names[0][:-3] + ".out")
    with open(inp, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ranked = rank_snapshot(data)
    parent = os.path.dirname(outp)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main(sys.argv)
