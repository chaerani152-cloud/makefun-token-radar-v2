// Survival Radar — Farm Sandbox (lib/sandbox.ts).
// What-if economics for ONE protocol, in the style of rank #3's Farm
// Sandbox (zaki-maulana Launch Ledger v10.1: Position / Drop / Horizon /
// Wage sliders), but with our own assumptions printed, not theirs.
// The sandbox NEVER changes the board, the odds, or the knapsack route:
// it answers "if I farm this protocol at this size, what do I get?"
// for a single protocol at slider settings the reader chooses.
//
// Economics (all dollars, all labelled on the dashboard):
//   gross drop   = odds_12m x drop% x position
//                  (expected airdrop: the drop only pays if the token
//                  launches, so it is probability-weighted by odds_12m)
//   carry        = position x 4.0% T-bill x weeks/52
//                  (the deposit could otherwise earn the T-bill rate)
//   gas          = the protocol's farm gas cost + $2 per farmed week
//                  ($2/week is the weekly-action gas in lib/farm.ts)
//   hours        = 0.75h setup (the 45 minutes of farm steps) +
//                  10 minutes per farmed week
//   labour       = hours x wage ($/h the reader's time is worth)
//   net          = gross drop - carry - gas - labour
//   net/hour     = net / hours
//   break-even   = the drop% at which net is exactly $0:
//                  (carry + gas + labour) / (odds_12m x position)
//   min deposit = the smallest position in the $1k-$100k grid whose
//                  net is positive at the current drop/weeks/wage.
// A position is only worth farming when net > 0 AND net/hour beats the
// reader's wage — the sandbox prints both, it never says "farm this".

export const SANDBOX_TBILL_ANNUAL = 0.04;
export const SANDBOX_SETUP_HOURS = 0.75;
export const SANDBOX_WEEKLY_MINUTES = 10;
export const SANDBOX_WEEKLY_GAS_USD = 2;
export const SANDBOX_POSITIONS = [1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000];
export const SANDBOX_DEFAULT = { position: 10_000, dropPct: 8, weeks: 12, wage: 25 };

export interface SandboxInput {
  /** Deposit size in dollars. */
  position: number;
  /** Expected airdrop as a percent of the position, if the token launches. */
  dropPct: number;
  /** Weeks the position is farmed. */
  weeks: number;
  /** What one hour of the reader's time is worth, in dollars. */
  wage: number;
  /** Launch odds within 12 months for this protocol (0..1). */
  odds12: number;
  /** The protocol's farm gas cost in dollars (from lib/farm.ts). */
  gasCost: number;
}

export interface SandboxResult {
  grossDrop: number;
  carry: number;
  gas: number;
  hours: number;
  labour: number;
  net: number;
  netPerHour: number;
  /** Break-even drop% (null when odds or position is zero). */
  breakEvenDropPct: number | null;
  /** Smallest grid position with net > 0 (null when none pays). */
  minDeposit: number | null;
}

const round2 = (n: number): number => Math.round(n * 100) / 100;

/** Net only, used by the min-deposit scan so it never recurses. */
function netOnly(input: SandboxInput): number {
  const { position, dropPct, weeks, wage, odds12, gasCost } = input;
  const grossDrop = odds12 * (dropPct / 100) * position;
  const carry = position * SANDBOX_TBILL_ANNUAL * (weeks / 52);
  const gas = gasCost + SANDBOX_WEEKLY_GAS_USD * weeks;
  const hours = SANDBOX_SETUP_HOURS + (SANDBOX_WEEKLY_MINUTES / 60) * weeks;
  return grossDrop - carry - gas - hours * wage;
}

/** The sandbox arithmetic for one protocol at one slider setting. */
export function sandboxMath(input: SandboxInput): SandboxResult {
  const { position, dropPct, weeks, wage, odds12, gasCost } = input;
  const grossDrop = round2(odds12 * (dropPct / 100) * position);
  const carry = round2(position * SANDBOX_TBILL_ANNUAL * (weeks / 52));
  const gas = round2(gasCost + SANDBOX_WEEKLY_GAS_USD * weeks);
  const hours = round2(SANDBOX_SETUP_HOURS + (SANDBOX_WEEKLY_MINUTES / 60) * weeks);
  const labour = round2(hours * wage);
  const net = round2(grossDrop - carry - gas - labour);
  const netPerHour = round2(net / hours);
  const breakEvenDropPct =
    odds12 > 0 && position > 0 ? round2(((carry + gas + labour) / (odds12 * position)) * 100) : null;
  let minDeposit: number | null = null;
  for (const p of SANDBOX_POSITIONS) {
    if (netOnly({ ...input, position: p }) > 0) {
      minDeposit = p;
      break;
    }
  }
  return { grossDrop, carry, gas, hours, labour, net, netPerHour, breakEvenDropPct, minDeposit };
}

/** Net/hour at each grid position, at the sandbox defaults. */
export function sensitivityTable(odds12: number, gasCost: number): Array<{ position: number; net: number; netPerHour: number }> {
  return SANDBOX_POSITIONS.map((position) => {
    const r = sandboxMath({
      position,
      dropPct: SANDBOX_DEFAULT.dropPct,
      weeks: SANDBOX_DEFAULT.weeks,
      wage: SANDBOX_DEFAULT.wage,
      odds12,
      gasCost,
    });
    return { position, net: r.net, netPerHour: r.netPerHour };
  });
}
