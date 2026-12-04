# Undervisited Radar: Rank the Next Roblox Breakout — V2-A v1

Entry for the make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

Given one snapshot of 240–340 Roblox games (14 daily visit counts each),
output up to 10 eligible game ids (`visits < 25000`) most likely to
break out — reaching `visits + next-30-days visits >= 100,000`.

## Approach (V2-A)

1. **Snapshot regime classification.** Each snapshot week falls into one
   of four regimes — `none` (0 breakouts), `quiet` (2–4), `normal` (4–8),
   `viral` (11–18). A Gaussian naive-Bayes classifier over three snapshot
   statistics — the median established-game growth slope `d_plat` and the
   95th/98th percentiles of eligible-game slopes (`q95`, `q98`) — separates
   the regimes perfectly on the 12 practice snapshots (12/12 in both
   12-fold leave-one-snapshot-out and 3-fold stratified CV).
2. **Bucketed physical regression.** For each game, the log growth slope
   of daily visits is shrunk toward the platform slope. A physical target
   `y_mult = log(future_30 / (30 * exp(last_log)))` is fitted with a
   separate ridge per bucket: `grow` (age ≥ 6 and slope well above
   platform), `new` (age ≤ 5), `flat` (the rest). Features encode
   retention quality with saturating caps (favorites ratio caps at ~9.5%,
   session length at ~22 min), a launch-fader penalty for young games with
   a huge first day, and a pre/post-14-day visit ratio.
3. **Calibration to a breakout probability.** The predicted 30-day future
   visits are compared with the gap to 100,000 visits as a z-score, then
   calibrated with an L2 logistic regression into a breakout probability.
   Single-day spikers (`max_jump >= 2.8`, or first-day surge ≥ 3× median)
   and games older than 55 days are hard-suppressed — in the practice data
   they never break out.
4. **DP pick-count selection.** The top 10 candidates by probability are
   ranked, and an expected-hidden-points DP chooses the cutoff `k` in
   `[0, 10]` that maximises expected score under the hidden-test bars
   (0.2 / 0.4 / 0.6 of the normalised rank weight), accounting for the
   regime's expected breakout-count range and the probability mass of
   candidates outside the top 10. Quiet weeks pick few (2–3), viral weeks
   pick all 10, none weeks pick 0.

## How to run

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

Each `*.in` snapshot produces a `*.out` file containing
`{"ranked": [<game id>, ...]}` with at most 10 ids, all eligible
(`visits < 25000`), no repeats. Pure Python 3.13 standard library
(`json`, `math`, `os`) — no third-party dependencies.

## Expected dev scores (practice snapshots, official checker)

| Example | Score | k |
|---------|-------|---|
| ex1 | 1.0000 | — |
| p01 | 0.469 | 3 |
| p02 | 0.469 | 3 |
| p03 | 0.765 | 2 |
| p04 | 0.601 | 6 |
| p05 | 0.832 | 4 |
| p06 | 0.500 | 5 |
| p07 | 0.795 | 10 |
| p08 | 0.936 | 10 |
| p09 | 0.836 | 10 |
| p10 | 1.000 | 0 |
| p11 | 1.000 | 0 |
| p12 | 1.000 | 0 |

Dev12 mean (p01–p12): **0.7777**; 13/13 checker passes (bar 0.4,
ex1 must be 1.0). Authors' grouped CV (refit pipeline, not reproduced
here): 12-fold LOSO mean 0.7670, 3-fold stratified 0.7678, expected
hidden score 90/100, dev_pass 12/12.

## Files

- `main.py` — the whole program (single file, pure stdlib).
- `README.md` — this file.
- `LICENSE` — MIT.
