# Survival Radar — Token Launch Radar v2

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/chaerani152-cloud/makefun-token-radar-v2/rank.svg)](https://make.fun/bounty/token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/chaerani152-cloud/makefun-token-radar-v2/reward.svg)](https://make.fun/bounty/token-radar-01)

Entry for the make.fun bounty "Build the best token launch radar" — see the bounty page at https://make.fun/bounty/token-radar-01 — $1,325 USDC, 10 paid places, closing 14 December 2026 at 17:00 WIB.

An original token launch radar built from the frozen DefiLlama snapshot of 14 November 2026: 758 protocols, a $50 million floor, and a 40-protocol watchlist of protocols with no token yet.

## What is different from the top 5

1. **Odds are a discrete-time hazard-logit, not a band-only hazard and not a plain logit.** One logistic regression whose linear predictor is a band intercept (5 age bands) plus per-protocol covariates: log TVL, change_7d, category/chain EB rates, peer category-age rate, family-token flag. Platt-calibrated on out-of-fold scores. The band hazard stays as a cross-check (both odds printed per row; 51 rows disagree by >0.25) and sets the horizon shape across 3/6/12/24 months.
2. **Two numbers for the odds, both printed, basis labelled.** Held-out 10-fold CV 12m: **AUC 0.802, Brier 0.183**. In-sample: **AUC 0.843, Brier 0.165**. The in-sample basis is what rank #1/#3 appear to report (0.842 / 0.155–0.157); the gap between 0.802 and 0.843 is in-sample optimism. The target set before the rebuild (Brier ≤0.160, AUC ≥0.840) is met in-sample on AUC and missed by 0.005 on Brier; on honest CV it is not met — and that is printed, not hidden.
3. **Family is the strongest feature — and it never boosts a deployment.** Family-token flag has IC 0.70, but a rankable row whose non-versioned sibling already has a gecko_id is set aside ("family token already traded", 7 rows): its token already exists, so it is not a fresh launch.
4. **Value is per-chain x category, not one global curve.** Multiples are median mcap/TVL of the 128 comps (mcap > 0) in the same (chain, category), falling back to category, then the global median 0.214. Walk-forward value median is x5.16 (Huber log-log cross-check x3.07, fold-2 split x4.91; median pred/actual 0.70 — a 30% low bias; best decile x1.38) — multiples are noisy in this snapshot (even in-sample-on-test, a leakage diagnostic, only reaches x3.20, and only 16% of test comps sit within x1.63), and that is printed instead of chasing rank #1's x1.63, which no honest curve reproduces on all comps.
5. **Farm is EV + knapsack, not net/hour per row.** One wallet's expected airdrop ($200 at the median multiple, capped $50-$1,000); FARM only when EV >= $150 and the odds_12m lower bound >= 0.25 — 7 FARM rows (was 10 before the Milestone-9 interval widening made the lower bound stricter; rank #1 has 11). The weekly route picks 7 FARM rows under 10 hours/week and $60 gas/week (total EV $1,719). Rank and action are split: rank #1 is NEVER farm.
6. **Bridges and wrapped/staked products are out.** 44 bridge rows and 12 wrapped/staked rows are set aside by name — the board ranks launches, not wrapped versions of traded tokens.
7. **Honest label on the cover.** Odds are validated against has_token TODAY (a proxy): held-out 12m AUC 0.802, Brier 0.183, ECE 0.048. The temporal walk-forward test is an expanding window with Platt-OOF throughout: fold 2 (train <=2024, test 2025–2026) gives 12m AUC 0.675, Brier 0.245; fold 1 (test 2024 only) gives AUC 0.647, Brier 0.319. The old single split (train <=2023, test 2024–2026) is kept as a labelled band-shift stress test (AUC 0.682, Brier 0.419): its training cohort covers only age band 4 (rate 0.785) while the test spans all bands (rate 0.406), so it measures extrapolation to unseen young cohorts — and seven honest recalibrations tested (Platt-OOF, Beta, shrinkage, intercept-only, age-stacked, raw) all stay above 0.41. The stationarity assumption is rejected as a prediction claim, and the cover says so. Bootstrap rank ranges (40 refits) cover 226/226 rows; 80% interval honesty (decile-rate coverage) is 77% after a 1.5x misspecification widening of the bootstrap intervals, calibrated on the aged rows.

## Accounting (758)

645 aged + 113 unknown-age; 416 has token / 342 pre-token; 226 ranked (watchlist 40/40); set aside: has token 416, CEX 42, versioned 11, bridge 44, wrapped/staked 12, family token already traded 7 (226 + 416 + 42 + 11 + 44 + 12 + 7 = 758); 128 valuation comps.

## How to run

Node 22, standard library only, no network:

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

Two runs write byte-identical output. See `GLOSSARY.md` and `docs/ADR-001.md`, `docs/ADR-002.md`, `docs/ADR-003.md`, `docs/ADR-004.md`, `docs/ADR-005.md` for the locked definitions and decisions.

## Files

- `main.ts` — entry point; `lib/odds.ts` (hazard-logit + Platt + family), `lib/hazard.ts` (band hazard, cross-check + horizon shape), `lib/value.ts` (multiples), `lib/farm.ts` (EV + knapsack), `lib/validate.ts` (held-out CV + in-sample + walk-forward + hold-out + WF value + interval honesty), `lib/model.ts` (board + dashboard data)
- `dashboard/` — static page (index.html + app.css + app.js, 24 KB total), horizon switcher, filters, search, detail view with hazard curve + What-If, Compare-4, CSV/JSON export, Farm Sandbox (Position/Drop/Horizon/Wage sliders with live net $/h, break-even drop% and min deposit; per-protocol break-even + $1k-$100k sensitivity table in the detail view)
- `screenshots/` — board, detail (Steakhouse Financial), filtered (FARM only), rendered from this dashboard
- `vendor/makefun-board.ts` — make.fun dossier library (vendored from the kit)
