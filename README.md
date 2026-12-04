# Undervisited Radar — Rank the Next Roblox Breakout

An offline program that reads a snapshot of Roblox games and ranks the under-25,000-visit games most likely to pass 100,000 visits within 30 days.

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hong1231239/makefun-roblox-rising-stars/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hong1231239/makefun-roblox-rising-stars/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## How it works

- Regime classification (Gaussian Naive Bayes) over the platform drift and the eligible games' growth-tail slopes: none / quiet / normal / viral weeks.
- Per-game breakout probability: hard filters for single-day spikes and old games, bucketed physical Ridge regression on the log 30-day multiplier (new / grow / flat buckets), then a 7-feature L2 logistic calibration.
- Pick count by exact bitmask DP over the top 10 candidates plus a Poisson tail for the rest, maximizing expected hidden points across the 0.2 / 0.4 / 0.6 bars, with a quiet-week cap of 2.

Pure Python 3.13 standard library, deterministic, no network. Reads `*.in` snapshots from `/input` (or `MAKEFUN_INPUT_DIR`) and writes `{"ranked": [...]}` to `/output` (or `MAKEFUN_OUTPUT_DIR`).

Referral code: `m1cjq5ww` — https://make.fun/r/m1cjq5ww
