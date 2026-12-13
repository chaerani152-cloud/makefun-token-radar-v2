// Survival Radar — value engine (lib/value.ts).
// Launch value = TVL x multiple(first-chain, category) x growth multiplier.
// The multiple is the median mcap/TVL of the 128 comps (mcap_usd > 0) in the
// same (chain, category); it falls back to the category median, then the
// global median 0.205. Multiples are fitted from the snapshot at runtime.

import { hasToken, type Snapshot, type SnapshotProtocol } from './hazard.ts';

export interface ValueFit {
  globalMultiple: number;
  byChainCategory: Record<string, number>;
  byCategory: Record<string, number>;
}

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const median = (xs: number[]): number => {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};

/** Fit every multiple from the comps (mcap_usd > 0). Groups with n < 3 are dropped. */
export function fitValue(snapshot: Snapshot): ValueFit {
  const comps = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
  const ratios = comps.map((p) => p.mcap_usd! / p.tvl_usd);
  const globalMultiple = median(ratios);
  const byChainCategory: Record<string, number> = {};
  const byCategory: Record<string, number> = {};
  const cc = new Map<string, number[]>();
  const cat = new Map<string, number[]>();
  for (const p of comps) {
    const chain = p.chains.length > 0 ? p.chains[0]! : 'none';
    const key = `${chain}||${p.category ?? 'none'}`;
    if (!cc.has(key)) cc.set(key, []);
    cc.get(key)!.push(p.mcap_usd! / p.tvl_usd);
    const ck = p.category ?? 'none';
    if (!cat.has(ck)) cat.set(ck, []);
    cat.get(ck)!.push(p.mcap_usd! / p.tvl_usd);
  }
  for (const [k, v] of cc) if (v.length >= 3) byChainCategory[k] = median(v);
  for (const [k, v] of cat) if (v.length >= 3) byCategory[k] = median(v);
  return { globalMultiple, byChainCategory, byCategory };
}

/** The multiple one protocol gets, with its fallback level named. */
export function multipleFor(p: SnapshotProtocol, fit: ValueFit): { multiple: number; level: string } {
  const chain = p.chains.length > 0 ? p.chains[0]! : 'none';
  const key = `${chain}||${p.category ?? 'none'}`;
  if (fit.byChainCategory[key] !== undefined) {
    return { multiple: clamp(fit.byChainCategory[key]!, 0.05, 1.05), level: 'chain x category' };
  }
  const ck = p.category ?? 'none';
  if (fit.byCategory[ck] !== undefined) {
    return { multiple: clamp(fit.byCategory[ck]!, 0.05, 1.05), level: 'category' };
  }
  return { multiple: clamp(fit.globalMultiple, 0.05, 1.05), level: 'global' };
}

/** Growth multiplier from change_7d, clamped [-60, +120]%, weight 0.5. */
export function growthMultiplier(p: SnapshotProtocol): { pct: number; mult: number } {
  const raw = typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : 0;
  const pct = clamp(raw, -60, 120);
  return { pct, mult: 1 + (pct / 100) * 0.5 };
}

/** Launch value: what the market cap would be if a token launched today. */
export function launchValue(p: SnapshotProtocol, fit: ValueFit): { value: number; multiple: number; level: string; growthMult: number } {
  const { multiple, level } = multipleFor(p, fit);
  const { mult } = growthMultiplier(p);
  return { value: Math.max(1, Math.round(p.tvl_usd * multiple * mult)), multiple, level, growthMult: mult };
}

/** Implied value = launch value x odds_12m. The board ranks by this. */
export function impliedValue(p: SnapshotProtocol, fit: ValueFit, odds12: number): number {
  const { value } = launchValue(p, fit);
  return Math.max(1, Math.round(value * odds12));
}

/** How many comps back the value fit, for the cover ledger. */
export function compCount(snapshot: Snapshot): number {
  return snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0).length;
}

export { hasToken };
