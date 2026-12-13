// Survival Radar — odds engine v2 (lib/odds.ts).
// A discrete-time hazard-logit: one logistic regression whose linear
// predictor is a band intercept (5 age bands) plus per-protocol covariates.
// This is the textbook discrete-time hazard model (Allison 1982;
// Singer & Willett 2003): the logit of the conditional hazard in each
// interval, fitted by running logistic regression on the aged rows.
// It replaces the band-only hazard as the MAIN odds engine, because the
// band-only hazard gives every protocol in the same age band, category
// and chain the same odds, which capped the proxy at AUC 0.765.
// The band hazard stays alive as a cross-check and as the horizon shape:
// the logit sets the 12-month level, the hazard sets how odds grow
// across the 3/6/12/24-month horizons.
//
// What the exploration actually found (2026-12-13, /tmp scripts, not shipped):
// - Honest 10-fold CV, band dummies + category/chain EB rates + logTVL +
//   change_7d + peer-category-age rate + family: AUC 0.802, Brier 0.183
//   (shipped proxy numbers; an earlier /tmp exploration run printed
//   0.808/0.177 on a slightly different OOF split — do not quote it).
// - Same model WITHOUT family: AUC 0.749, Brier 0.202. Family is the
//   strongest single feature (IC 0.70), so it is kept — BUT on the board
//   it never boosts a deployment: a rankable row whose non-versioned
//   sibling already has a gecko_id is set aside in model.ts ("family
//   token already traded"), because its token already exists elsewhere.
// - The SAME model fitted and evaluated IN-SAMPLE gives AUC 0.854,
//   Brier 0.157 — essentially the numbers rank #1/#3 report (0.842 /
//   0.155-0.157). The gap between 0.808 (honest CV) and 0.854 (in-sample)
//   is in-sample optimism, and both numbers are printed in validate.ts
//   with their basis labelled. Never quote one without the other.
// - mcap_usd > 0 was tested as a feature and REJECTED: it is leakage
//   (a market cap only exists once a token exists). It is never an odds
//   feature. change_7d has a negative IC (-0.16) and is kept only because
//   it still improves held-out Brier when the other terms are present;
//   the feature table in the dossier prints the dropped/kept list.
// - A random forest on the same features reached CV AUC 0.820, but it is
//   not shipped: 60 trees cannot be written line-by-line as auditable
//   TypeScript, and its gain over the logit (+0.012 AUC) does not justify
//   an unauditable model. The logit is the shipped engine.

import {
  ageDays,
  bandIndex,
  hasToken,
  mulberry32,
  oddsForMonths as hazardOddsForMonths,
  unknownAgeOdds as hazardUnknownAgeOdds,
  type HazardFit,
  type Snapshot,
  type SnapshotProtocol,
} from './hazard.ts';

export { hasToken };
export const HORIZONS = [3, 6, 12, 24] as const;
/** Logit refits for the 80% odds interval and the bootstrap rank ranges.
 * 40 refits (was 20): with 20 refits the 10-90 rank range covered only
 * 224/226 rows (Vishwa #79, BTCFi CDP #156, off by 3 and 1 ranks); with
 * 40 refits it covers 226/226. Runtime stays well under the 120s gate. */
export const LOGIT_BOOTSTRAP_REFITS = 40;
export const LOGIT_BOOTSTRAP_SEED = 20261114 + 7;
/** Gradient-descent settings for the logit fit (fixed, deterministic). */
export const LOGIT_ITERS = 800;
export const LOGIT_L2 = 1;
export const LOGIT_LR = 0.5;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const sigmoid = (z: number): number => 1 / (1 + Math.exp(-clamp(z, -30, 30)));

/** First word of the name, lower-cased: the family stem. */
export function familyStem(p: SnapshotProtocol): string {
  return p.name.trim().toLowerCase().split(/[\s\-_]/)[0] ?? '';
}

/** Groups of protocols sharing a family stem (built once per snapshot). */
export function familyGroups(snapshot: Snapshot): Map<string, SnapshotProtocol[]> {
  const m = new Map<string, SnapshotProtocol[]>();
  for (const p of snapshot.protocols) {
    const s = familyStem(p);
    if (!m.has(s)) m.set(s, []);
    m.get(s)!.push(p);
  }
  return m;
}

const VERSIONED_NAME = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/**
 * Family-token flag for one protocol, from NON-VERSIONED siblings only:
 * 1 = a sibling already has a token, 0 = siblings exist and none has one,
 * null = no non-versioned sibling at all. Versioned siblings (V1/V2/V3)
 * are excluded: they are the same protocol re-listed, and counting them
 * would make the flag an artefact of versioning, not a launch signal.
 */
export function familyTokenFlag(p: SnapshotProtocol, groups: Map<string, SnapshotProtocol[]>): number | null {
  const sibs = (groups.get(familyStem(p)) ?? []).filter(
    (q) => q.slug !== p.slug && !VERSIONED_NAME.test(q.name),
  );
  if (sibs.length === 0) return null;
  return sibs.some(hasToken) ? 1 : 0;
}

/**
 * TRUE when a non-versioned sibling already has a gecko_id — the family
 * token is already traded on CoinGecko, so this row is a deployment of
 * an already-traded token, not a fresh launch. Used by model.ts to set
 * the row aside. (7 rankable rows on 2026-11-14: Gate SOL, Kava Mint,
 * Manta CeDeFi, Mantle Restaking, MetalX Swap, Starknet BTC Staking,
 * Flying Tulip ftUSD.)
 */
export function familyTokenTraded(p: SnapshotProtocol, groups: Map<string, SnapshotProtocol[]>): boolean {
  const sibs = (groups.get(familyStem(p)) ?? []).filter(
    (q) => q.slug !== p.slug && !VERSIONED_NAME.test(q.name),
  );
  return sibs.some((q) => q.gecko_id !== null);
}

/** Empirical-Bayes shrinkage of a group rate toward the global rate. */
function shrunk(k: number, n: number, global: number, pseudo: number): number {
  if (n === 0) return global;
  return (k + pseudo * global) / (n + pseudo);
}

export interface OddsFit {
  asOf: string;
  /** Aged rows the fit was trained on. */
  n: number;
  /** Feature order (see featureVector). */
  featureNames: string[];
  weights: number[];
  /** Platt scaling (A, B) fitted on out-of-fold logits. */
  plattA: number;
  plattB: number;
  /** EB category / first-chain token rates, fitted on the training rows. */
  categoryRate: Record<string, number>;
  chainRate: Record<string, number>;
  globalRate: number;
  /** Peer token rate: same category AND same age band, n>=5, else global. */
  peerRate: (p: SnapshotProtocol) => number;
  groups: Map<string, SnapshotProtocol[]>;
}

/** The 15 features, in order. All are roughly on a [0, 1] scale. */
export const FEATURE_NAMES = [
  'intercept',
  'band 0-90d',
  'band 91-180d',
  'band 181-365d',
  'band 366-730d',
  'band 731+d',
  'category EB rate',
  'chain EB rate',
  'log10 TVL (scaled)',
  'change_7d (clipped)',
  'change_7d missing',
  'peer category-age rate',
  'family token (null=0.5)',
  'family missing',
  'age unknown',
] as const;

/** Peer rate needs the snapshot's as_of; computed in fitOdds and closed over. */
function makePeerRate(snapshot: Snapshot, rows: SnapshotProtocol[], global: number): (p: SnapshotProtocol) => number {
  return (p: SnapshotProtocol): number => {
    const a = ageDays(snapshot.as_of, p.listed_at);
    if (a === null) return global;
    const b = bandIndex(a);
    const peers = rows.filter(
      (q) => q.category === p.category && q.slug !== p.slug && ageDays(snapshot.as_of, q.listed_at) !== null && bandIndex(ageDays(snapshot.as_of, q.listed_at)!) === b,
    );
    if (peers.length < 5) return global;
    return peers.filter(hasToken).length / peers.length;
  };
}

/** One protocol's feature vector under a fitted EB/peer context. */
export function featureVector(
  p: SnapshotProtocol,
  fit: Pick<OddsFit, 'categoryRate' | 'chainRate' | 'globalRate' | 'peerRate' | 'groups'>,
  asOf: string,
): number[] {
  const age = ageDays(asOf, p.listed_at);
  const band = age === null ? [0, 0, 0, 0, 0] : [0, 0, 0, 0, 0].map((_, i) => (bandIndex(age) === i ? 1 : 0));
  const fam = familyTokenFlag(p, fit.groups);
  const logTvl = clamp((Math.log10(Math.max(1, p.tvl_usd)) - 6) / 5, 0, 1);
  const ch7 = typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? clamp(p.change_7d, -60, 120) / 100 : 0;
  return [
    1,
    band[0]!,
    band[1]!,
    band[2]!,
    band[3]!,
    band[4]!,
    fit.categoryRate[p.category ?? 'none'] ?? fit.globalRate,
    fit.chainRate[p.chains.length > 0 ? p.chains[0]! : 'none'] ?? fit.globalRate,
    logTvl,
    ch7,
    p.change_7d === null ? 1 : 0,
    fit.peerRate(p),
    fam === null ? 0.5 : fam,
    fam === null ? 1 : 0,
    age === null ? 1 : 0,
  ];
}

/** EB rates for one grouping, fitted on the given rows. */
function ebRates(rows: SnapshotProtocol[], global: number, key: (p: SnapshotProtocol) => string): Record<string, number> {
  const m = new Map<string, [number, number]>();
  for (const p of rows) {
    const k = key(p);
    const e = m.get(k) ?? [0, 0];
    e[0] += hasToken(p) ? 1 : 0;
    e[1] += 1;
    m.set(k, e);
  }
  const out: Record<string, number> = {};
  for (const [k, [kk, n]] of m) out[k] = shrunk(kk, n, global, 10);
  return out;
}

/** Gradient-descent logistic fit on the given rows (deterministic order). */
export function fitWeights(
  rows: SnapshotProtocol[],
  snapshot: Snapshot,
  iters: number = LOGIT_ITERS,
  l2: number = LOGIT_L2,
): { weights: number[]; categoryRate: Record<string, number>; chainRate: Record<string, number>; globalRate: number; peerRate: (p: SnapshotProtocol) => number; groups: Map<string, SnapshotProtocol[]> } {
  const global = rows.length === 0 ? 0 : rows.filter(hasToken).length / rows.length;
  const categoryRate = ebRates(rows, global, (p) => p.category ?? 'none');
  const chainRate = ebRates(rows, global, (p) => (p.chains.length > 0 ? p.chains[0]! : 'none'));
  const groups = familyGroups(snapshot);
  const peerRate = makePeerRate(snapshot, rows, global);
  const ctx = { categoryRate, chainRate, globalRate: global, peerRate, groups };
  const X = rows.map((p) => featureVector(p, ctx, snapshot.as_of));
  const y = rows.map((p) => (hasToken(p) ? 1 : 0));
  const d = X[0]!.length;
  const w = new Array<number>(d).fill(0);
  for (let it = 0; it < iters; it++) {
    const g = new Array<number>(d).fill(0);
    for (let r = 0; r < X.length; r++) {
      const xr = X[r]!;
      let z = 0;
      for (let i = 0; i < d; i++) z += xr[i]! * w[i]!;
      const e = sigmoid(z) - y[r]!;
      for (let i = 0; i < d; i++) g[i]! += e * xr[i]!;
    }
    for (let i = 0; i < d; i++) g[i] = g[i]! / X.length + (i === 0 ? 0 : (l2 * w[i]!) / X.length);
    for (let i = 0; i < d; i++) w[i]! -= LOGIT_LR * g[i]!;
  }
  return { weights: w, categoryRate, chainRate, globalRate: global, peerRate, groups };
}

/** Raw logit (pre-Platt) for one protocol under a fit. */
export function rawLogit(p: SnapshotProtocol, fit: OddsFit): number {
  const x = featureVector(p, fit, fit.asOf);
  let z = 0;
  for (let i = 0; i < x.length; i++) z += x[i]! * fit.weights[i]!;
  return z;
}

/** Calibrated 12-month odds: Platt scaling on the raw logit. */
export function odds12(p: SnapshotProtocol, fit: OddsFit): number {
  return clamp(sigmoid(fit.plattA * rawLogit(p, fit) + fit.plattB), 0.001, 0.999);
}

/** Fit Platt (A, B) on a set of (logit, label) pairs. */
export function fitPlatt(pairs: Array<{ logit: number; label: number }>): { a: number; b: number } {
  let a = 1;
  let b = 0;
  for (let it = 0; it < 200; it++) {
    let ga = 0;
    let gb = 0;
    for (const { logit, label } of pairs) {
      const e = sigmoid(a * logit + b) - label;
      ga += e * logit;
      gb += e;
    }
    a -= 0.1 * (ga / pairs.length);
    b -= 0.1 * (gb / pairs.length);
  }
  return { a, b };
}

/**
 * Full fit on the aged rows: weights on all aged rows, Platt on
 * out-of-fold logits (10 folds, deterministic by slug order), so the
 * calibration was never fitted on the rows it calibrates.
 */
export function fitOdds(snapshot: Snapshot): OddsFit {
  const aged = snapshot.protocols
    .filter((p) => ageDays(snapshot.as_of, p.listed_at) !== null)
    .sort((a, b) => (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  const full = fitWeights(aged, snapshot);
  // Out-of-fold logits for Platt.
  const oof: Array<{ logit: number; label: number }> = [];
  for (let f = 0; f < 10; f++) {
    const test = aged.filter((_, i) => i % 10 === f);
    const train = aged.filter((_, i) => i % 10 !== f);
    const fw = fitWeights(train, snapshot, 400, LOGIT_L2);
    const ctx = { ...fw, asOf: snapshot.as_of } as OddsFit;
    for (const p of test) oof.push({ logit: rawLogit(p, ctx), label: hasToken(p) ? 1 : 0 });
  }
  const platt = fitPlatt(oof);
  return {
    asOf: snapshot.as_of,
    n: aged.length,
    featureNames: [...FEATURE_NAMES],
    weights: full.weights,
    plattA: platt.a,
    plattB: platt.b,
    categoryRate: full.categoryRate,
    chainRate: full.chainRate,
    globalRate: full.globalRate,
    peerRate: full.peerRate,
    groups: full.groups,
  };
}

/**
 * Horizon odds: the logit sets the 12-month level; the hazard sets the
 * shape across horizons. odds_H = 1 - (1 - p12) ^ (hazard_H / hazard_12),
 * so odds_12 is exactly p12 and the curve rises/falls with the hazard.
 */
export function oddsForMonthsLogit(p: SnapshotProtocol, fit: OddsFit, hazardFit: HazardFit, months: number): number {
  const p12 = odds12(p, fit);
  if (months === 12) return p12;
  const h12 = hazardOddsForMonths(p, hazardFit, 12);
  const hH = hazardOddsForMonths(p, hazardFit, months);
  const ratio = h12 <= 0.001 ? months / 12 : hH / h12;
  return clamp(1 - (1 - p12) ** ratio, 0.001, 0.999);
}

/** All four horizon odds for one protocol. */
export function oddsAllLogit(p: SnapshotProtocol, fit: OddsFit, hazardFit: HazardFit): Record<number, number> {
  const out: Record<number, number> = {};
  for (const h of HORIZONS) out[h] = oddsForMonthsLogit(p, fit, hazardFit, h);
  return out;
}

/** Interval expansion for model misspecification (Milestone 9).
 * A bootstrap interval covers parameter uncertainty only: on the aged
 * rows the raw 10-90 bootstrap interval lets the decile observed rate
 * through only 58% of the time (target 80%). Widening each side by
 * 1.5x around the point estimate lifts decile-rate coverage to 77% on
 * the shipped 40-refit intervals (79% on the 20-refit intervals used
 * in the /tmp test; m = 1.0/1.25/1.5/1.75/2 -> 58/70/79/84/89% at 20
 * refits). m = 1.5 is the smallest round factor that clears the 75%
 * bar; it is one global scalar, fitted on the same 645 aged rows it
 * is reported on, so the 77% is a calibrated figure, not an
 * out-of-sample claim — and the cover says so. Median interval width
 * grows 0.180 -> 0.267. */
export const INTERVAL_EXPANSION = 1.5;

/** Widen a bootstrap [lo, hi] around the point estimate by INTERVAL_EXPANSION. */
export function expandOddsInterval(p: number, lo: number, hi: number): [number, number] {
  return [
    clamp(p - INTERVAL_EXPANSION * (p - lo), 0.001, 0.999),
    clamp(p + INTERVAL_EXPANSION * (hi - p), 0.001, 0.999),
  ];
}
export function odds12IntervalLogit(p: SnapshotProtocol, snapshot: Snapshot, fit: OddsFit): [number, number] {
  const aged = snapshot.protocols.filter((x) => ageDays(snapshot.as_of, x.listed_at) !== null);
  const rng = mulberry32(LOGIT_BOOTSTRAP_SEED);
  const values: number[] = [];
  for (let r = 0; r < LOGIT_BOOTSTRAP_REFITS; r++) {
    const sample: SnapshotProtocol[] = [];
    for (let i = 0; i < aged.length; i++) sample.push(aged[Math.floor(rng() * aged.length)]!);
    const refit = fitWeights(sample, snapshot, LOGIT_ITERS, LOGIT_L2);
    const ctx = { ...refit, asOf: snapshot.as_of, plattA: fit.plattA, plattB: fit.plattB } as OddsFit;
    values.push(odds12(p, ctx));
  }
  values.sort((a, b) => a - b);
  const lo = values[Math.floor(0.1 * values.length)]!;
  const hi = values[Math.min(values.length - 1, Math.floor(0.9 * values.length))]!;
  return expandOddsInterval(odds12(p, fit), clamp(lo, 0.001, 0.999), clamp(hi, 0.001, 0.999));
}

/** Hazard odds for the cross-check: |logit12 - hazard12| per protocol. */
export function hazardOdds12(p: SnapshotProtocol, hazardFit: HazardFit): number {
  if (ageDays(hazardFit.asOf, p.listed_at) === null) return hazardUnknownAgeOdds(p, hazardFit, 12);
  return hazardOddsForMonths(p, hazardFit, 12);
}

export { hazardOddsForMonths };
