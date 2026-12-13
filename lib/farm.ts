// Survival Radar — farm engine (lib/farm.ts).
// EV = odds_12m x airdrop_value - (1 - odds_12m) x farm_cost.
// A farmer never captures the whole launch market cap: airdrop_value is ONE
// wallet's expected airdrop, $200 at the median multiple (0.205), scaled by
// the protocol's multiple and capped [$50, $1,000]. Without this cap the EV
// would be billions and every row would read FARM — the first build did
// exactly that (portfolio EV $8.7B) and it was wrong.
// FARM only when EV > 0 AND the lower bound of odds_12m > 0.15.
// The FARM hurdle was tightened in the odds rebuild (2026-12-13): EV >=
// $150 and odds_12m lower bound >= 0.25, so only ~a dozen rows farm —
// the v2 build's 52 FARM rows were far looser than rank #1's 11.
// The weekly route is a knapsack: FARM rows picked greedily by EV per hour
// under 10 hours/week and $60 gas/week. Farm steps are concrete actions with
// a cost and a time each, and the step costs MUST sum to the stated total
// (checked in validate.ts).

import type { SnapshotProtocol } from './hazard.ts';

export type Verdict = 'FARM' | 'WATCH' | 'NEVER';

export interface FarmPlan {
  verdict: Verdict;
  reason: string;
  ev: number;
  farmCost: number;
  gasCost: number;
  /** One wallet's expected airdrop value (for the Farm Sandbox). */
  airdropValue: number;
  hoursPerWeek: number;
  steps: Array<{ text: string; cost: number; timeMinutes: number }>;
  totalCost: number;
  totalMinutes: number;
  kellyStake: number;
}

/** Capital tier from TVL, and the gas budget for the plan. */
export function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedge.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one market position on ${name}.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** One wallet's expected airdrop value: $200 at the median multiple, scaled, capped. */
export function airdropValue(multiple: number): number {
  return Math.min(1000, Math.max(50, Math.round((200 * multiple) / 0.214)));
}

/** Fractional Kelly stake (half-Kelly) for a wallet tier, capped at the tier. */
export function kellyStake(ev: number, airdrop: number, tier: number): number {
  if (airdrop <= 0 || ev <= 0) return 0;
  const edge = ev / airdrop;
  const stake = Math.round((edge * airdrop * 0.5) / 10) * 10;
  return Math.max(0, Math.min(tier, stake));
}

/** Build one protocol's farm plan. `age` is its age in days (null = unknown). */
export function farmPlan(
  p: SnapshotProtocol,
  age: number | null,
  odds12: number,
  odds12Lo: number,
  launchValue: number,
  multiple: number,
): FarmPlan {
  const capital = capitalFor(p);
  const chain = chainOf(p);
  const hold = holdDaysFor(age);
  const gasCost = capital >= 150 ? 24 : 16;
  const farmCost = capital + gasCost;
  const airdrop = airdropValue(multiple);
  const ev = Math.round(odds12 * airdrop - (1 - odds12) * farmCost);
  let verdict: Verdict;
  let reason: string;
  if (ev >= 150 && odds12Lo >= 0.25) {
    verdict = 'FARM';
    reason = `EV $${ev.toLocaleString('en-US')} >= $150 and odds_12m lower bound ${odds12Lo.toFixed(2)} >= 0.25.`;
  } else if (ev > 0) {
    verdict = 'WATCH';
    reason = `EV $${ev.toLocaleString('en-US')} > 0 but below the $150 FARM hurdle or odds_12m lower bound ${odds12Lo.toFixed(2)} < 0.25: too uncertain to farm.`;
  } else {
    verdict = 'NEVER';
    reason = `EV $${ev.toLocaleString('en-US')} <= 0: the expected loss exceeds the expected launch value.`;
  }
  const weeklyGas = 2;
  const steps: FarmPlan['steps'] = [
    { text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`, cost: 3, timeMinutes: 5 },
    { text: actionFor(p, capital, chain), cost: capital + (capital >= 150 ? 8 : 4), timeMinutes: 15 },
    { text: `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.`, cost: weeklyGas, timeMinutes: 10 },
    { text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`, cost: 0, timeMinutes: 0 },
    { text: `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.`, cost: 0, timeMinutes: 10 },
    { text: `Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.`, cost: 0, timeMinutes: 5 },
  ];
  const totalCost = steps.reduce((n, s) => n + s.cost, 0);
  const totalMinutes = steps.reduce((n, s) => n + s.timeMinutes, 0);
  return {
    verdict,
    reason,
    ev,
    farmCost,
    gasCost,
    airdropValue: airdrop,
    hoursPerWeek: 0.5,
    steps,
    totalCost,
    totalMinutes,
    kellyStake: kellyStake(ev, airdrop, 1000),
  };
}

/** One step as a board string: action, cost and time, 20..600 chars. */
export function stepText(step: { text: string; cost: number; timeMinutes: number }): string {
  const cost = step.cost === 0 ? 'no extra cost' : `$${step.cost}`;
  const time = step.timeMinutes === 0 ? 'no extra time' : `${step.timeMinutes} minutes`;
  let s = `${step.text} Cost: ${cost}. Time: ${time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

export interface RoutePick {
  slug: string;
  ev: number;
  hoursPerWeek: number;
  gasPerWeek: number;
}

/**
 * Weekly knapsack route: FARM rows only, greedy by EV per hour,
 * under 10 hours/week and $60 gas/week.
 */
export function knapsackRoute(rows: Array<{ slug: string; verdict: Verdict; ev: number }>): { picks: RoutePick[]; totalEv: number; totalHours: number; totalGas: number } {
  const farm = rows
    .filter((r) => r.verdict === 'FARM')
    .map((r) => ({ slug: r.slug, ev: r.ev, hoursPerWeek: 0.5, gasPerWeek: 2 }))
    .sort((a, b) => b.ev / b.hoursPerWeek - a.ev / a.hoursPerWeek || (a.slug < b.slug ? -1 : 1));
  const picks: RoutePick[] = [];
  let hours = 0;
  let gas = 0;
  let totalEv = 0;
  for (const r of farm) {
    if (hours + r.hoursPerWeek > 10 || gas + r.gasPerWeek > 60) continue;
    picks.push(r);
    hours += r.hoursPerWeek;
    gas += r.gasPerWeek;
    totalEv += r.ev;
  }
  return { picks, totalEv, totalHours: hours, totalGas: gas };
}
