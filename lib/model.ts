// Survival Radar — board model (lib/model.ts).
// One snapshot in, one ranked board out. The board ranks every rankable
// pre-token protocol: watchlist 40 first by coverage, then every other
// rankable protocol. Ranked by implied value = launch value x odds_12m,
// where odds_12m now comes from the discrete-time hazard-logit
// (lib/odds.ts). The band hazard stays as a cross-check: every row carries
// both odds, and rows where they disagree by more than 0.25 are flagged.

import {
  ageDays,
  bandIndex,
  fitHazard,
  hasToken,
  mulberry32,
  protocolHazard,
  type HazardFit,
  type Snapshot,
  type SnapshotProtocol,
} from './hazard.ts';
import {
  familyGroups,
  familyTokenTraded,
  fitOdds,
  fitWeights,
  expandOddsInterval,
  hazardOdds12,
  odds12,
  oddsAllLogit,
  LOGIT_BOOTSTRAP_REFITS,
  LOGIT_BOOTSTRAP_SEED,
  LOGIT_ITERS,
  type OddsFit,
} from './odds.ts';
import { fitValue, impliedValue, launchValue, compCount } from './value.ts';
import { farmPlan, knapsackRoute, stepText, type Verdict } from './farm.ts';
import { sandboxMath, sensitivityTable, SANDBOX_DEFAULT, type SandboxResult } from './sandbox.ts';
import { checkFarmArithmetic, validateAll, type Validation } from './validate.ts';

export type { Snapshot, SnapshotProtocol };
export { hasToken };

export const MODEL_VERSION = 'survival-radar-2';

const DAY_MS = 86_400_000;

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const finite = (value: unknown, fallback: number): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Bridge / wrapped / staked products of already-traded tokens: they are not
 * pre-token launches, however large their TVL. The bounty asks for protocols
 * that are NOT wrapped/staked products of traded tokens. */
const BRIDGE_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Cross Chain Bridge']);
const WRAPPED = /staked|wrapped|wbtc|fbtc|tbtc|cbeth|reth|steth|weth/i;

/**
 * Whether a protocol is one the board may rank: pre-token, not an exchange,
 * not a versioned pool, not a bridge/wrapped/staked product of a traded
 * token, and not a deployment of a family whose token is already traded
 * (a non-versioned sibling with a gecko_id). The family rule is new in v2:
 * the family-token feature is the strongest odds predictor, but on the
 * board it must never BOOST a deployment — a deployment's token already
 * exists, so it is not a fresh launch.
 */
export function isRankable(p: SnapshotProtocol, groups?: Map<string, SnapshotProtocol[]>): boolean {
  if (hasToken(p) || p.category === 'CEX' || VERSIONED.test(p.name)) return false;
  if (p.category !== null && BRIDGE_CATEGORIES.has(p.category)) return false;
  if (WRAPPED.test(p.slug) || WRAPPED.test(p.name)) return false;
  if (groups !== undefined && familyTokenTraded(p, groups)) return false;
  return true;
}

/** Why a protocol is set aside, or null when it is ranked. */
export function setAsideReason(p: SnapshotProtocol, groups?: Map<string, SnapshotProtocol[]>): string | null {
  if (hasToken(p)) return 'has token';
  if (p.category === 'CEX') return 'centralised exchange';
  if (VERSIONED.test(p.name)) return 'versioned pool of another protocol';
  if (p.category !== null && BRIDGE_CATEGORIES.has(p.category)) return 'bridge of traded tokens';
  if (WRAPPED.test(p.slug) || WRAPPED.test(p.name)) return 'wrapped/staked product of a traded token';
  if (groups !== undefined && familyTokenTraded(p, groups)) return 'family token already traded';
  return null;
}

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  unknown_age: boolean;
  implied_value_usd: number;
  launch_value_usd: number;
  multiple: number;
  multiple_level: string;
  odds: Record<number, number>;
  odds12_lo: number;
  odds12_hi: number;
  hazard: number | null;
  /** Logit 12-month odds (the shipped engine) and hazard 12-month odds (cross-check). */
  logit_odds12: number;
  hazard_odds12: number;
  /** TRUE when |logit12 - hazard12| > 0.25: the two engines disagree. */
  odds_disagree: boolean;
  /** Bootstrap rank range (20 logit refits): [10th, 90th] percentile rank. */
  rank_lo: number;
  rank_hi: number;
  verdict: Verdict;
  ev_usd: number;
  kelly_stake_usd: number;
  farm_steps: string[];
  /** Farm Sandbox inputs for this row (gas cost + expected airdrop). */
  farm_cost_usd: number;
  gas_cost_usd: number;
  airdrop_usd: number;
  /** Sandbox result at the defaults ($10k, 8% drop, 12 weeks, $25/h). */
  sandbox_default: SandboxResult;
  /** Net/hour at each grid position ($1k-$100k), same defaults otherwise. */
  sandbox_sensitivity: Array<{ position: number; net: number; netPerHour: number }>;
}

export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  age_days: number | null;
  unknown_age: boolean;
  implied_value_usd: number;
  launch_value_usd: number;
  odds: Record<number, number>;
  odds12_lo: number;
  odds12_hi: number;
  hazard: number | null;
  logit_odds12: number;
  hazard_odds12: number;
  odds_disagree: boolean;
  rank_lo: number;
  rank_hi: number;
  verdict: Verdict;
  ev_usd: number;
  kelly_stake_usd: number;
  farm_steps: string[];
  farm_cost_usd: number;
  gas_cost_usd: number;
  airdrop_usd: number;
  sandbox_default: SandboxResult;
  sandbox_sensitivity: Array<{ position: number; net: number; netPerHour: number }>;
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

export interface Accounting {
  total: number;
  aged: number;
  unknownAge: number;
  hasToken: number;
  preToken: number;
  ranked: number;
  watchlist: number;
  setAsideHasToken: number;
  setAsideCex: number;
  setAsideVersioned: number;
  setAsideBridge: number;
  setAsideWrapped: number;
  setAsideFamily: number;
  comps: number;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  accounting: Accounting;
  bandHazard: number[];
  bandN: number[];
  bandK: number[];
  globalTokenRate: number;
  /** Logit weights + Platt, printed so every odds number recomputes. */
  logitWeights: number[];
  logitFeatureNames: string[];
  logitPlatt: { a: number; b: number };
  logitN: number;
  validation: Validation;
  portfolio: { picks: string[]; totalEv: number; totalHours: number; totalGas: number };
  verdictCounts: Record<string, number>;
  rows: RadarRow[];
  live: LiveRow[];
}

/** 20 logit bootstrap refits, fixed seed, for intervals and rank ranges. */
export function bootstrapLogitFits(snapshot: Snapshot): OddsFit[] {
  const aged = snapshot.protocols.filter((p) => ageDays(snapshot.as_of, p.listed_at) !== null);
  const rng = mulberry32(LOGIT_BOOTSTRAP_SEED);
  const main = fitOdds(snapshot);
  const fits: OddsFit[] = [];
  for (let r = 0; r < LOGIT_BOOTSTRAP_REFITS; r++) {
    const sample: SnapshotProtocol[] = [];
    for (let i = 0; i < aged.length; i++) sample.push(aged[Math.floor(rng() * aged.length)]!);
    const fw = fitWeights(sample, snapshot, LOGIT_ITERS, 1);
    fits.push({ ...fw, asOf: snapshot.as_of, n: sample.length, featureNames: main.featureNames, plattA: main.plattA, plattB: main.plattB });
  }
  return fits;
}

/** The protocols the board ranks, strongest first, with ranks 1..n. */
export function buildBoard(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const hazardFit = fitHazard(snapshot);
  const logitFit = fitOdds(snapshot);
  const valueFit = fitValue(snapshot);
  const bootFits = bootstrapLogitFits(snapshot);
  const validation = validateAll(snapshot, hazardFit, logitFit, bootFits);
  const groups = familyGroups(snapshot);
  // The watchlist is the floor: every slug ranks even if an exclusion rule
  // would otherwise set it aside.
  const rankable = snapshot.protocols.filter((p) => isRankable(p, groups) || snapshot.watchlist.includes(p.slug));
  const scored = rankable.map((p) => {
    const age = ageDays(snapshot.as_of, p.listed_at);
    const odds = oddsAllLogit(p, logitFit, hazardFit);
    const bootOdds = bootFits.map((f) => odds12(p, f)).sort((a, b) => a - b);
    const [lo, hi] = expandOddsInterval(
      odds[12]!,
      bootOdds[Math.floor(0.1 * bootOdds.length)]!,
      bootOdds[Math.min(bootOdds.length - 1, Math.floor(0.9 * bootOdds.length))]!,
    );
    const hz12 = hazardOdds12(p, hazardFit);
    const lv = launchValue(p, valueFit);
    const implied = impliedValue(p, valueFit, odds[12]!);
    const plan = farmPlan(p, age, odds[12]!, lo, lv.value, lv.multiple);
    return { p, age, odds, lo, hi, hz12, lv, implied, plan };
  });
  scored.sort(
    (a, b) =>
      b.implied - a.implied ||
      b.odds[12]! - a.odds[12]! ||
      (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0),
  );
  // Bootstrap rank ranges: re-rank the board under each refit.
  const rankSamples = new Map<string, number[]>();
  for (const s of scored) rankSamples.set(s.p.slug, []);
  for (const f of bootFits) {
    const re = scored
      .map((s) => ({ slug: s.p.slug, implied: Math.max(1, Math.round(s.lv.value * odds12(s.p, f))) }))
      .sort((a, b) => b.implied - a.implied || (a.slug < b.slug ? -1 : 1));
    re.forEach((r, i) => rankSamples.get(r.slug)!.push(i + 1));
  }
  const rankRange = (slug: string): [number, number] => {
    const v = [...rankSamples.get(slug)!].sort((a, b) => a - b);
    return [v[Math.floor(0.1 * v.length)]!, v[Math.min(v.length - 1, Math.floor(0.9 * v.length))]!];
  };
  const board: BoardRow[] = scored.map((s, i) => {
    const [rlo, rhi] = rankRange(s.p.slug);
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      token_status: 'pre-token',
      age_days: s.age,
      unknown_age: s.age === null,
      implied_value_usd: s.implied,
      launch_value_usd: s.lv.value,
      multiple: Math.round(s.lv.multiple * 1e4) / 1e4,
      multiple_level: s.lv.level,
      odds: s.odds,
      odds12_lo: Math.round(s.lo * 1e4) / 1e4,
      odds12_hi: Math.round(s.hi * 1e4) / 1e4,
      hazard: protocolHazard(s.p, hazardFit),
      logit_odds12: Math.round(s.odds[12]! * 1e4) / 1e4,
      hazard_odds12: Math.round(s.hz12 * 1e4) / 1e4,
      odds_disagree: Math.abs(s.odds[12]! - s.hz12) > 0.25,
      rank_lo: rlo,
      rank_hi: rhi,
      verdict: s.plan.verdict,
      ev_usd: s.plan.ev,
      kelly_stake_usd: s.plan.kellyStake,
      farm_steps: s.plan.steps.map(stepText),
      farm_cost_usd: s.plan.farmCost,
      gas_cost_usd: s.plan.gasCost,
      airdrop_usd: s.plan.airdropValue,
      sandbox_default: sandboxMath({
        position: SANDBOX_DEFAULT.position,
        dropPct: SANDBOX_DEFAULT.dropPct,
        weeks: SANDBOX_DEFAULT.weeks,
        wage: SANDBOX_DEFAULT.wage,
        odds12: s.odds[12]!,
        gasCost: s.plan.gasCost,
      }),
      sandbox_sensitivity: sensitivityTable(s.odds[12]!, s.plan.gasCost),
    };
  });
  const farmFailures = checkFarmArithmetic(
    scored.map((s) => ({ slug: s.p.slug, steps: s.plan.steps, totalCost: s.plan.totalCost })),
  );
  if (farmFailures.length > 0) throw new Error(`farm arithmetic failed: ${farmFailures.slice(0, 3).join('; ')}`);
  validation.farmArithmeticChecked = board.length;
  validation.farmArithmeticOk = farmFailures.length === 0;

  const live: LiveRow[] = snapshot.protocols
    .filter((p) => hasToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, 24)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));

  const route = knapsackRoute(board.map((r) => ({ slug: r.slug, verdict: r.verdict, ev: r.ev_usd })));
  const verdictCounts: Record<string, number> = { FARM: 0, WATCH: 0, NEVER: 0 };
  for (const r of board) verdictCounts[r.verdict] = (verdictCounts[r.verdict] ?? 0) + 1;
  const accounting: Accounting = {
    total: snapshot.protocols.length,
    aged: hazardFit.agedCount,
    unknownAge: snapshot.protocols.length - hazardFit.agedCount,
    hasToken: snapshot.protocols.filter(hasToken).length,
    preToken: snapshot.protocols.filter((p) => !hasToken(p)).length,
    ranked: board.length,
    watchlist: snapshot.watchlist.length,
    setAsideHasToken: snapshot.protocols.filter(hasToken).length,
    setAsideCex: snapshot.protocols.filter((p) => !hasToken(p) && p.category === 'CEX').length,
    setAsideVersioned: snapshot.protocols.filter((p) => !hasToken(p) && p.category !== 'CEX' && VERSIONED.test(p.name)).length,
    setAsideBridge: snapshot.protocols.filter((p) => !hasToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name) && p.category !== null && BRIDGE_CATEGORIES.has(p.category)).length,
    setAsideWrapped: snapshot.protocols.filter(
      (p) => setAsideReason(p, groups) === 'wrapped/staked product of a traded token',
    ).length,
    setAsideFamily: snapshot.protocols.filter(
      (p) => setAsideReason(p, groups) === 'family token already traded',
    ).length,
    comps: compCount(snapshot),
  };
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    accounting,
    bandHazard: hazardFit.bandHazard,
    bandN: hazardFit.bandN,
    bandK: hazardFit.bandK,
    globalTokenRate: hazardFit.globalRate,
    logitWeights: logitFit.weights,
    logitFeatureNames: logitFit.featureNames,
    logitPlatt: { a: logitFit.plattA, b: logitFit.plattB },
    logitN: logitFit.n,
    validation,
    portfolio: {
      picks: route.picks.map((p) => p.slug),
      totalEv: route.totalEv,
      totalHours: route.totalHours,
      totalGas: route.totalGas,
    },
    verdictCounts,
    rows: board.map((r) => ({
      rank: r.rank,
      slug: r.slug,
      name: r.name,
      category: r.category,
      chains: r.chains,
      tvl_usd: r.tvl_usd,
      change_7d: r.change_7d,
      age_days: r.age_days,
      unknown_age: r.unknown_age,
      implied_value_usd: r.implied_value_usd,
      launch_value_usd: r.launch_value_usd,
      odds: r.odds,
      odds12_lo: r.odds12_lo,
      odds12_hi: r.odds12_hi,
      hazard: r.hazard,
      logit_odds12: r.logit_odds12,
      hazard_odds12: r.hazard_odds12,
      odds_disagree: r.odds_disagree,
      rank_lo: r.rank_lo,
      rank_hi: r.rank_hi,
      verdict: r.verdict,
      ev_usd: r.ev_usd,
      kelly_stake_usd: r.kelly_stake_usd,
      farm_steps: r.farm_steps,
      farm_cost_usd: r.farm_cost_usd,
      gas_cost_usd: r.gas_cost_usd,
      airdrop_usd: r.airdrop_usd,
      sandbox_default: r.sandbox_default,
      sandbox_sensitivity: r.sandbox_sensitivity,
    })),
    live,
  };
  return { board, radar };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

/** Why a board is not one the gate will take, or null. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slugs: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value`;
  }
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch, no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}

export { bandIndex };
