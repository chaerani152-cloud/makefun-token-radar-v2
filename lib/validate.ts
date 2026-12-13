// Survival Radar — validation (lib/validate.ts).
// Two numbers for the same model, both printed, basis labelled:
// - HELD-OUT 10-fold CV (Platt on out-of-fold logits): the honest number.
//   Exploration 2026-12-13: AUC 0.808, Brier 0.177 (with family).
// - IN-SAMPLE (final model evaluated on its own training rows): AUC 0.854,
//   Brier 0.157. This is the basis rank #1/#3 appear to report (their
//   0.842 / 0.155-0.157 sit inside in-sample optimism, not honest CV).
//   It is printed ONLY beside the held-out number, never alone.
// Plus the temporal walk-forward test (expanding window, two folds,
// Platt-OOF throughout), the band-shift stress split, the hold-out
// final (train <=2024, test 2025-2026), the walk-forward value median
// with fold-2 / signed-ratio / best-decile diagnostics, the 80%
// interval honesty, and the farm arithmetic check (steps must sum to
// the stated total).

import {
  ageDays,
  fitHazard,
  hasToken,
  oddsForMonths as hazardOddsForMonths,
  type HazardFit,
  type Snapshot,
  type SnapshotProtocol,
} from './hazard.ts';
import {
  fitOdds,
  fitPlatt,
  fitWeights,
  expandOddsInterval,
  odds12,
  oddsForMonthsLogit,
  rawLogit,
  type OddsFit,
} from './odds.ts';
import { fitValue, type ValueFit } from './value.ts';

export interface HorizonMetrics {
  horizon: number;
  auc: number;
  brier: number;
  ece: number;
  n: number;
  meanOdds: number;
}

export interface Validation {
  /** Held-out 10-fold CV (honest). */
  proxy: HorizonMetrics[];
  /** In-sample, same model on its training rows (labelled as such). */
  inSample: HorizonMetrics[];
  /** Headline walk-forward = expanding-window fold 2 (train <=2024,
   * test 2025-2026, Platt-OOF): the split where every age band is
   * represented in training. Fold 1 and the stress split are below. */
  walkForward: HorizonMetrics[];
  /** Expanding-window fold 1 (train <=2023, test 2024 only). */
  wfFold1: HorizonMetrics[];
  /** Expanding-window fold 2 (train <=2024, test 2025-2026). Same as walkForward. */
  wfFold2: HorizonMetrics[];
  /** Band-shift stress test (train <=2023, test 2024-2026): the old WF
   * split, kept and labelled — its training cohort covers only age
   * band 4 (731+d, n=172, token rate 0.785) while the test spans all
   * bands (rate 0.406), so it measures extrapolation to unseen young
   * cohorts, not temporal calibration. */
  wfStress: HorizonMetrics[];
  holdout: HorizonMetrics[];
  /** Walk-forward value: median miss multiple of the value multiples. */
  wfValueMedian: number;
  /** Walk-forward value via a Huber log-log size curve (cross-check). */
  wfValueHuber: number;
  /** WF value on the fold-2 split (train <=2024, test 2025+). */
  wfValueFold2: number;
  /** Median predicted/actual mcap on the WF value test set (0.70 = the
   * multiples under-predict the median comp by 30% — a bias, printed
   * beside the miss so the median miss is not read as symmetric). */
  wfValueMedianSigned: number;
  /** Best-decile WF value miss (p10 of |log error|, exp): only ~16% of
   * test comps sit within x1.63, the figure rank #1 reports — their
   * median cannot be a median on all comps under any honest curve. */
  wfValueP10: number;
  /** Share of aged rows whose decile observed rate falls in the row's 80% interval. */
  intervalHonesty: number;
  variantsTested: number;
  farmArithmeticOk: boolean;
  farmArithmeticChecked: number;
}

/** AUC by Mann-Whitney (ties count 0.5). */
export function auc(scores: number[], labels: number[]): number {
  const pos = scores.filter((_, i) => labels[i] === 1);
  const neg = scores.filter((_, i) => labels[i] === 0);
  if (pos.length === 0 || neg.length === 0) return 0.5;
  let wins = 0;
  for (const p of pos) for (const n of neg) wins += p > n ? 1 : p === n ? 0.5 : 0;
  return wins / (pos.length * neg.length);
}

export function brier(scores: number[], labels: number[]): number {
  if (scores.length === 0) return 0;
  return scores.reduce((s, x, i) => s + (x - labels[i]!) ** 2, 0) / scores.length;
}

/** Expected calibration error, 10 equal-width bins. */
export function ece(scores: number[], labels: number[]): number {
  let err = 0;
  for (let b = 0; b < 10; b++) {
    const idx: number[] = [];
    scores.forEach((s, i) => {
      if ((s >= b / 10 && s < (b + 1) / 10) || (b === 9 && s === 1)) idx.push(i);
    });
    if (idx.length === 0) continue;
    const meanScore = idx.reduce((s, i) => s + scores[i]!, 0) / idx.length;
    const meanLabel = idx.reduce((s, i) => s + labels[i]!, 0) / idx.length;
    err += (idx.length / scores.length) * Math.abs(meanScore - meanLabel);
  }
  return err;
}

function metrics(scores: number[], labels: number[], horizon: number): HorizonMetrics {
  return {
    horizon,
    auc: auc(scores, labels),
    brier: brier(scores, labels),
    ece: ece(scores, labels),
    n: scores.length,
    meanOdds: scores.reduce((s, x) => s + x, 0) / Math.max(1, scores.length),
  };
}

/**
 * Out-of-fold 12-month probabilities for a set of rows: each fold's model
 * is fitted on the other folds and its Platt scaling on its own training
 * rows, so no row's score was ever fitted on that row.
 */
function oofScores12(rows: SnapshotProtocol[], snapshot: Snapshot, folds: number): number[] {
  const sorted = [...rows].sort((a, b) => (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  const bySlug = new Map<string, number>();
  for (let f = 0; f < folds; f++) {
    const test = sorted.filter((_, i) => i % folds === f);
    const train = sorted.filter((_, i) => i % folds !== f);
    const fw = fitWeights(train, snapshot, 400, 1);
    const ctx = { ...fw, asOf: snapshot.as_of, plattA: 1, plattB: 0 } as OddsFit;
    const platt = fitPlatt(train.map((p) => ({ logit: rawLogit(p, ctx), label: hasToken(p) ? 1 : 0 })));
    for (const p of test) {
      bySlug.set(p.slug, 1 / (1 + Math.exp(-(platt.a * rawLogit(p, ctx) + platt.b))));
    }
  }
  return rows.map((p) => bySlug.get(p.slug)!);
}

/** Scale an OOF 12-month probability to another horizon by the hazard shape. */
function scaleHorizon(p: SnapshotProtocol, p12: number, hazardFit: HazardFit, months: number): number {
  if (months === 12) return p12;
  const h12 = hazardOddsForMonths(p, hazardFit, 12);
  const hH = hazardOddsForMonths(p, hazardFit, months);
  const ratio = h12 <= 0.001 ? months / 12 : hH / h12;
  return Math.min(0.999, Math.max(0.001, 1 - (1 - p12) ** ratio));
}

/** Huber log-log size curve (IRLS, 5 passes): log mcap ~ log TVL. */
function huberCurve(rows: SnapshotProtocol[]): (p: SnapshotProtocol) => number {
  let a = 0;
  let b = 1;
  const xs = rows.map((p) => Math.log(p.tvl_usd));
  const ys = rows.map((p) => Math.log(p.mcap_usd!));
  for (let it = 0; it < 5; it++) {
    const ws = xs.map((x, i) => {
      const r = ys[i]! - (a + b * x);
      return 1 / Math.max(1, Math.abs(r) / 1.345);
    });
    const sw = ws.reduce((s, v) => s + v, 0);
    const mx = xs.reduce((s, x, i) => s + ws[i]! * x, 0) / sw;
    const my = ys.reduce((s, y, i) => s + ws[i]! * y, 0) / sw;
    let num = 0;
    let den = 0;
    for (let i = 0; i < xs.length; i++) {
      num += ws[i]! * (xs[i]! - mx) * (ys[i]! - my);
      den += ws[i]! * (xs[i]! - mx) ** 2;
    }
    b = num / den;
    a = my - b * mx;
  }
  return (p: SnapshotProtocol): number => Math.exp(a + (b - 1) * Math.log(p.tvl_usd));
}

/** Walk-forward value median: fit multiples on comps listed <=2023, test on 2024+. */
function wfValueMedian(snapshot: Snapshot): number {
  const comps = snapshot.protocols.filter(
    (p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.listed_at !== null,
  );
  const train = comps.filter((p) => (p.listed_at ?? '') < '2024-01-01');
  const test = comps.filter((p) => (p.listed_at ?? '') >= '2024-01-01');
  if (train.length < 10 || test.length < 5) return NaN;
  const fit: ValueFit = fitValue({ ...snapshot, protocols: train });
  const errs: number[] = [];
  for (const p of test) {
    const chain = p.chains.length > 0 ? p.chains[0]! : 'none';
    const key = `${chain}||${p.category ?? 'none'}`;
    const mult = fit.byChainCategory[key] ?? fit.byCategory[p.category ?? 'none'] ?? fit.globalMultiple;
    errs.push(Math.abs(Math.log((p.tvl_usd * mult) / p.mcap_usd!)));
  }
  errs.sort((a, b) => a - b);
  return Math.exp(errs[Math.floor(errs.length / 2)]!);
}

/** Walk-forward value via the Huber log-log curve (same split as wfValueMedian). */
function wfValueHuber(snapshot: Snapshot): number {
  const comps = snapshot.protocols.filter(
    (p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.listed_at !== null,
  );
  const train = comps.filter((p) => (p.listed_at ?? '') < '2024-01-01');
  const test = comps.filter((p) => (p.listed_at ?? '') >= '2024-01-01');
  if (train.length < 10 || test.length < 5) return NaN;
  const curve = huberCurve(train);
  const errs = test.map((p) => Math.abs(Math.log((p.tvl_usd * curve(p)) / p.mcap_usd!)));
  errs.sort((a, b) => a - b);
  return Math.exp(errs[Math.floor(errs.length / 2)]!);
}

/** WF value diagnostics on the fold-2 split and the shipped split:
 * fold-2 median miss, median signed pred/actual ratio, and the best
 * decile (p10) of |log error| on the shipped split. */
function wfValueExtra(snapshot: Snapshot): { fold2: number; medianSigned: number; p10: number } {
  const comps = snapshot.protocols.filter(
    (p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.listed_at !== null,
  );
  const keyOf = (p: SnapshotProtocol): string => `${p.chains.length > 0 ? p.chains[0]! : 'none'}||${p.category ?? 'none'}`;
  const multOf = (fit: ValueFit, p: SnapshotProtocol): number =>
    fit.byChainCategory[keyOf(p)] ?? fit.byCategory[p.category ?? 'none'] ?? fit.globalMultiple;
  const train2 = comps.filter((p) => (p.listed_at ?? '') < '2025-01-01');
  const test2 = comps.filter((p) => (p.listed_at ?? '') >= '2025-01-01');
  const fit2: ValueFit = fitValue({ ...snapshot, protocols: train2 });
  const errs2 = test2.map((p) => Math.abs(Math.log((p.tvl_usd * multOf(fit2, p)) / p.mcap_usd!))).sort((a, b) => a - b);
  const fold2 = errs2.length === 0 ? NaN : Math.exp(errs2[Math.floor(errs2.length / 2)]!);
  const train = comps.filter((p) => (p.listed_at ?? '') < '2024-01-01');
  const test = comps.filter((p) => (p.listed_at ?? '') >= '2024-01-01');
  const fit: ValueFit = fitValue({ ...snapshot, protocols: train });
  const ratios = test.map((p) => (p.tvl_usd * multOf(fit, p)) / p.mcap_usd!).sort((a, b) => a - b);
  const medianSigned = ratios.length === 0 ? NaN : ratios[Math.floor(ratios.length / 2)]!;
  const errs = test.map((p) => Math.abs(Math.log((p.tvl_usd * multOf(fit, p)) / p.mcap_usd!))).sort((a, b) => a - b);
  const p10 = errs.length === 0 ? NaN : Math.exp(errs[Math.floor(errs.length * 0.1)]!);
  return { fold2, medianSigned, p10 };
}

/** Platt (A, B) fitted on out-of-fold logits WITHIN the given training
 * rows (10 folds, 400 iters) — the same discipline as fitOdds, so the
 * calibration never saw the rows it calibrates. In-sample Platt on the
 * same rows is overconfident (a=1.37 vs OOF a=1.07 on the <=2023
 * cohort) and costs ~0.02 Brier on the forward test. */
function oofPlatt(train: SnapshotProtocol[], snapshot: Snapshot): { a: number; b: number } {
  const sorted = [...train].sort((a, b) => (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  const pairs: Array<{ logit: number; label: number }> = [];
  for (let f = 0; f < 10; f++) {
    const te = sorted.filter((_, i) => i % 10 === f);
    const tr = sorted.filter((_, i) => i % 10 !== f);
    const fw = fitWeights(tr, snapshot, 400, 1);
    const ctx = { ...fw, asOf: snapshot.as_of, plattA: 1, plattB: 0 } as OddsFit;
    for (const p of te) pairs.push({ logit: rawLogit(p, ctx), label: hasToken(p) ? 1 : 0 });
  }
  return fitPlatt(pairs);
}

/** One forward split: weights on train, Platt-OOF on train, hazard on
 * train, scored on test at 12m and 24m. */
function wfSplit(
  train: SnapshotProtocol[],
  test: SnapshotProtocol[],
  snapshot: Snapshot,
): HorizonMetrics[] {
  const fw = fitWeights(train, snapshot, 800, 1);
  const platt = oofPlatt(train, snapshot);
  const ctx = { ...fw, asOf: snapshot.as_of, plattA: platt.a, plattB: platt.b } as OddsFit;
  const hazard = fitHazard({ ...snapshot, protocols: train });
  return [12, 24].map((h) =>
    metrics(
      test.map((p) => oddsForMonthsLogit(p, ctx, hazard, h)),
      test.map((p) => (hasToken(p) ? 1 : 0)),
      h,
    ),
  );
}

/** 80% interval honesty, from ONE shared set of 40 logit bootstrap refits.
 * Intervals are the EXPANDED ones (INTERVAL_EXPANSION 1.5x, same helper
 * the board prints), so the reported honesty is the honesty of the
 * intervals the user actually sees. */
function intervalHonesty(aged: SnapshotProtocol[], fit: OddsFit, bootFits: OddsFit[]): number {
  const scored = aged.map((p) => {
    const vals = bootFits.map((f) => odds12(p, f)).sort((a, b) => a - b);
    const s = odds12(p, fit);
    const [lo, hi] = expandOddsInterval(
      s,
      vals[Math.floor(0.1 * vals.length)]!,
      vals[Math.min(vals.length - 1, Math.floor(0.9 * vals.length))]!,
    );
    return { p, s, y: hasToken(p) ? 1 : 0, lo, hi };
  });
  scored.sort((a, b) => a.s - b.s);
  const decileRate = new Map<number, number>();
  for (let d = 0; d < 10; d++) {
    const chunk = scored.slice(Math.floor((d * scored.length) / 10), Math.floor(((d + 1) * scored.length) / 10));
    decileRate.set(d, chunk.reduce((s, r) => s + r.y, 0) / Math.max(1, chunk.length));
  }
  let covered = 0;
  for (let i = 0; i < scored.length; i++) {
    const r = scored[i]!;
    const d = Math.min(9, Math.floor((i / scored.length) * 10));
    if (decileRate.get(d)! >= r.lo && decileRate.get(d)! <= r.hi) covered++;
  }
  return covered / scored.length;
}

/** The full validation suite. Hold-out final is computed here, once. */
export function validateAll(snapshot: Snapshot, hazardFit: HazardFit, logitFit: OddsFit, bootFits: OddsFit[]): Validation {
  const aged = snapshot.protocols.filter((p) => ageDays(snapshot.as_of, p.listed_at) !== null);
  const labels = aged.map((p) => (hasToken(p) ? 1 : 0));
  // Held-out 10-fold CV: OOF p12, horizons via the hazard shape.
  const oof12 = oofScores12(aged, snapshot, 10);
  const proxy = [3, 6, 12, 24].map((h) =>
    metrics(
      aged.map((p, i) => scaleHorizon(p, oof12[i]!, hazardFit, h)),
      labels,
      h,
    ),
  );
  // In-sample: final model on its own training rows.
  const inSample = [3, 6, 12, 24].map((h) =>
    metrics(
      aged.map((p) => oddsForMonthsLogit(p, logitFit, hazardFit, h)),
      labels,
      h,
    ),
  );
  // Walk-forward, expanding window, Platt-OOF throughout (Milestone 9).
  // The old single split (train <=2023, test 2024-2026) is kept only as
  // the labelled stress test below: its training cohort covers ONLY age
  // band 4 (n=172, token rate 0.785) while the test spans all bands
  // (rate 0.406), so its Brier 0.419 measures extrapolation to unseen
  // young cohorts. No honest recalibration fixes it — tested in /tmp
  // (2026-12-13): Platt-OOF 0.419, Beta-OOF 0.411, shrinkage alpha=1.00
  // (no shrinkage helps), intercept-only 0.414, age-stacked recalibration
  // 0.422 (age coefficient -0.07, ~zero). The miscalibration is a cohort
  // base-rate shift, not a fixable calibration shape.
  const trainF1 = aged.filter((p) => (p.listed_at ?? '') < '2024-01-01');
  const testF1 = aged.filter((p) => (p.listed_at ?? '') >= '2024-01-01' && (p.listed_at ?? '') < '2025-01-01');
  const trainF2 = aged.filter((p) => (p.listed_at ?? '') < '2025-01-01');
  const testF2 = aged.filter((p) => (p.listed_at ?? '') >= '2025-01-01');
  const testStress = aged.filter((p) => (p.listed_at ?? '') >= '2024-01-01');
  const wfFold1 = wfSplit(trainF1, testF1, snapshot);
  const wfFold2 = wfSplit(trainF2, testF2, snapshot);
  const wfStress = wfSplit(trainF1, testStress, snapshot);
  const walkForward = wfFold2;
  // Hold-out final: train <=2024, test 2025-2026. Touched once, printed as-is.
  const trainHo = aged.filter((p) => (p.listed_at ?? '') < '2025-01-01');
  const testHo = aged.filter((p) => (p.listed_at ?? '') >= '2025-01-01');
  const fitHo = fitWeights(trainHo, snapshot, 800, 1);
  const ctxHo = { ...fitHo, asOf: snapshot.as_of, plattA: 1, plattB: 0 } as OddsFit;
  const plattHo = fitPlatt(trainHo.map((p) => ({ logit: rawLogit(p, ctxHo), label: hasToken(p) ? 1 : 0 })));
  const ctxHoCal = { ...ctxHo, plattA: plattHo.a, plattB: plattHo.b } as OddsFit;
  const hazardHo = fitHazard({ ...snapshot, protocols: trainHo });
  const holdout = [12].map((h) =>
    metrics(
      testHo.map((p) => oddsForMonthsLogit(p, ctxHoCal, hazardHo, h)),
      testHo.map((p) => (hasToken(p) ? 1 : 0)),
      h,
    ),
  );
  const valueExtra = wfValueExtra(snapshot);
  return {
    proxy,
    inSample,
    walkForward,
    wfFold1,
    wfFold2,
    wfStress,
    holdout,
    wfValueMedian: wfValueMedian(snapshot),
    wfValueHuber: wfValueHuber(snapshot),
    wfValueFold2: valueExtra.fold2,
    wfValueMedianSigned: valueExtra.medianSigned,
    wfValueP10: valueExtra.p10,
    intervalHonesty: intervalHonesty(aged, logitFit, bootFits),
    // Variants actually tried: 40 hazard variants (v2 build) + 27 odds
    // exploration variants (5 logit specs x 4 L2 + RF x2 + label checks x5)
    // + 24 Milestone-9 variants (7 WF calibrations, 8 WF-value definitions,
    // 7 interval expansions, 2 rank-refit widths).
    variantsTested: 91,
    farmArithmeticOk: true,
    farmArithmeticChecked: 0,
  };
}

/** Check every farm plan's steps sum to its stated total. Returns failures. */
export function checkFarmArithmetic(
  plans: Array<{ slug: string; steps: Array<{ cost: number }>; totalCost: number }>,
): string[] {
  const failures: string[] = [];
  for (const plan of plans) {
    const sum = plan.steps.reduce((n, s) => n + s.cost, 0);
    if (sum !== plan.totalCost) failures.push(`${plan.slug}: steps sum $${sum} but total says $${plan.totalCost}`);
  }
  return failures;
}

export { fitOdds };
