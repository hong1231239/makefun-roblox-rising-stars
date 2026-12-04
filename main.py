"""Roblox Undervisited Radar — V2-A v1 (pure stdlib, Python 3.13).

Model (fitted on the 12 practice snapshots, 68 breakouts):
  1. Snapshot regime: Gaussian-NB classifier over (d_plat, q95, q98)
     into none / quiet (2-4 breakouts) / normal (4-8) / viral (11-18).
  2. Per-game breakout probability: bucketed physical ridge on
     y_mult = log(future_30 / (30 * exp(last_log))) — buckets grow
     (age>=6, s_raw-d_plat>0.03), new (age<=5), flat (rest) — turned
     into a z-score vs the 100k-visit gap, then L2-logistic calibration.
     Hard filters: single-day spikes (max_jump>=2.8 or first-day
     surge) and age>55 are suppressed to ~0 probability.
  3. Pick-count selection: expected-hidden-points DP over k in [0,10],
     scoring bars 0.2/0.4/0.6 under the regime's breakout-count range.
Eligible games: visits < 25000. Reads MAKEFUN_INPUT_DIR / *.in,
writes MAKEFUN_OUTPUT_DIR / *.out as {"ranked": [...]}.
"""
import json, math, os

WEIGHTS = [1.0 / math.log2(i + 2) for i in range(10)]
CUM_W = [sum(WEIGHTS[:k]) for k in range(11)]
REG_M = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
PARAMS = {"reg":{"none":[[-0.025495,0.040986,0.05447],[0.004,0.012,0.012]],"quiet":[[-0.010658,0.090848,0.106182],[0.004,0.012,0.012]],"normal":[[-0.001192,0.14301,0.160145],[0.004,0.012,0.012]],"viral":[[0.024849,0.207893,0.239359],[0.004,0.012,0.012]]},"grow":[-0.584666,[1.745269,0.81993,5.666239,0.183865,1.034187,0.11346,0.001001,0.097509,4.310514,1.00671,1.771517,0.061729,-0.030529],0.47101],"new":[0.135571,[1.642045,3.408863,0.412254,0.150774,0.231074,-0.141582,-0.542993,3.9947,2.384548,0.440601,-0.034074],0.808476],"flat":[0.053714,[-0.610052,9.184251,0.161165,8.09124,-0.194464,-0.041554,-0.058833],0.494036],"cal":[-2.530329,[0.825626,-0.440599,0.22018,0.988008,0.65275,2.430424,-2.590396,40.879969]]}

def linreg(ys):
    n = len(ys)
    if n < 2:
        return 0.0, (ys[-1] if n else 0.0), 0.0
    xm = (n - 1) * 0.5
    ym = sum(ys) / n
    sxx = sum((i - xm) ** 2 for i in range(n))
    slope = sum((i - xm) * (ys[i] - ym) for i in range(n)) / sxx if sxx > 0.0 else 0.0
    return slope, ym + slope * (n - 1 - xm), sxx

def quantile(arr, q):
    s = sorted(arr)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])

def snapshot_stats(games):
    est_s, elig_s = [], []
    for g in games:
        nz = [float(v) for v in g["daily_visits"] if v > 0]
        if len(nz) < 6:
            continue
        if max(nz[i + 1] / nz[i] for i in range(len(nz) - 1)) >= 3.0:
            continue
        s, _, _ = linreg([math.log(v) for v in nz])
        (est_s if g["visits"] >= 25000 else elig_s).append(s)
    if len(est_s) < 5 or len(elig_s) < 10:
        return {"d_plat": 0.0, "q95": 0.15, "q98": 0.18, "is_small": True}
    return {
        "d_plat": quantile(est_s, 0.5),
        "q95": quantile(elig_s, 0.95),
        "q98": quantile(elig_s, 0.98),
        "is_small": False,
    }

def regime_probs(snap):
    if snap["is_small"]:
        return {"none": 0.0, "quiet": 0.2, "normal": 0.6, "viral": 0.2}
    x = (snap["d_plat"], snap["q95"], snap["q98"])
    logp = {}
    for reg, (mu, sd) in PARAMS["reg"].items():
        logp[reg] = -0.5 * sum(((x[i] - mu[i]) / sd[i]) ** 2 for i in range(3)) - sum(math.log(sd[i]) for i in range(3))
    m = max(logp.values())
    exps = {r: math.exp(v - m) for r, v in logp.items()}
    s = sum(exps.values())
    return {r: v / s for r, v in exps.items()}

def dot(c, x):
    return sum(a * b for a, b in zip(c, x))

def score_game(g, snap):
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

    is_spike = max_jump >= 2.8 or (first_over_med >= 3.0 and n_nz >= 5)
    is_old = 1.0 if age > 55 else 0.0
    if is_spike or age > 55:
        return 1e-5

    log_fav_cap = math.log(min(fav_r, 0.095) + 0.005)
    log_sess_cap = math.log(min(sess, 22.0) + 1.0)
    q_fav = (log_fav_cap - math.log(0.015)) / (math.log(0.10) - math.log(0.015))
    q_sess = (log_sess_cap - math.log(4.0)) / (math.log(23.0) - math.log(4.0))
    q_ret = 0.5 * min(1.0, max(-0.3, q_fav)) + 0.5 * min(1.0, max(-0.3, q_sess))
    log_need = math.log(max(1.0, 100000.0 - vis))
    launch_hi = (1.0 if age <= 14 else 0.0) * max(0.0, math.log(dv0 / 1000.0))
    is_age1 = 1.0 if age == 1 else 0.0
    q98 = snap["q98"]

    if age <= 5:
        b = "new"
        xv = [s_shrunk, s_pos * q_ret, q_ret, log_fav_cap, log_sess_cap, math.log(dv0), launch_hi, d_plat, q98, is_age1, float(age)]
    elif (s_raw - d_plat) > 0.03:
        b = "grow"
        xv = [s_pos, s_raw, s_pos * q_ret, s_pos * log_fav_cap, s_pos * log_sess_cap, q_ret, log_fav_cap, log_sess_cap, d_plat, q98, launch_hi, pre_ratio, math.log(age + 1.0)]
    else:
        b = "flat"
        xv = [s_rel, s_neg, q_ret, d_plat, launch_hi, pre_ratio, is_old]

    bias, coef, sig = PARAMS[b]
    ym = bias + dot(coef, xv)
    z = (math.log(30.0) + last_log + ym - log_need) / sig

    cal_b, cal_c = PARAMS["cal"]
    zf = [z, 1.0 if b == "new" else 0.0, 1.0 if b == "flat" else 0.0, is_age1, is_old, q_ret, launch_hi, d_plat]
    logit = max(-30.0, min(30.0, cal_b + dot(cal_c, zf)))
    return 1.0 / (1.0 + math.exp(-logit))

def choose_picks(cands, probs, reg_p):
    if reg_p["none"] > 0.5 or not cands:
        return []
    order = sorted(range(len(cands)), key=lambda i: (-probs[i], cands[i]["id"]))
    top_ids = [cands[i]["id"] for i in order[:10]]
    p = [min(1.0 - 1e-6, max(1e-6, probs[i])) for i in order[:10]]
    rest_mean = sum(probs[i] for i in order[10:])
    K = len(top_ids)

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
                pr *= (1.0 - p[j])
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
    for k in range(1, K + 1):
        val_nn = 0.0
        for reg, (lo, hi) in REG_M.items():
            rw = reg_p[reg] / p_non_none
            if rw < 1e-4:
                continue
            if lo >= 10:
                den = CUM_W[10]
                ev = 0.0
                for m in range(n_masks):
                    sc = cum_gain[m][k - 1] / den
                    pts = (1.0 if sc >= 0.2 - 1e-9 else 0.0) + (1.0 if sc >= 0.4 - 1e-9 else 0.0) + (1.0 if sc >= 0.6 - 1e-9 else 0.0)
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
                        pts = (1.0 if sc >= 0.2 - 1e-9 else 0.0) + (1.0 if sc >= 0.4 - 1e-9 else 0.0) + (1.0 if sc >= 0.6 - 1e-9 else 0.0)
                        ev_r += mask_prob[m] * pts
                    ev_reg += pr_r * ev_r * 2.0
                val_nn += rw * ev_reg
        tot = (1.0 - reg_p["none"]) * val_nn
        if tot > best_val:
            best_val = tot
            best_k = k
    return top_ids[:best_k]

def solve_snapshot(snap_data):
    games = snap_data.get("games", [])
    snap = snapshot_stats(games)
    reg_p = regime_probs(snap)
    cands = [g for g in games if g["visits"] < 25000]
    probs = [score_game(g, snap) for g in cands]
    return choose_picks(cands, probs, reg_p)

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for fn in sorted(os.listdir(in_dir)):
        if not fn.endswith(".in"):
            continue
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
            data = json.load(f)
        picks = solve_snapshot(data)
        out_path = os.path.join(out_dir, fn[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ranked": picks}, f, separators=(",", ":"))

if __name__ == "__main__":
    main()
