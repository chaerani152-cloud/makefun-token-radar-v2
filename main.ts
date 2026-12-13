// Survival Radar — Token Launch Radar v2 (Node 22, standard library only).
// Reads the sealed snapshot, fits the discrete hazard per age band, values
// every pre-token protocol by launch value x odds_12m, writes board.json,
// data.js, the dashboard and screenshots, then dossier.json.
// Run: mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardIssue, buildBoard, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));

const TEXT_MAX_BYTES = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };
const IMAGE_NAME = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const withEquals = process.argv.find((a) => a.startsWith(`--${name}=`));
  return withEquals === undefined ? fallback : withEquals.slice(name.length + 3);
}

const inputArg = arg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`token radar: no snapshot at ${inputFile}: pass --input <snapshot.json|directory> or mount the sealed /input\n`);
  process.exit(2);
}
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const snapshot = parseSnapshot(readFileSync(inputFile, 'utf8'));
const { board, radar } = buildBoard(snapshot);
const issue = boardIssue(board, snapshot);
if (issue !== null) {
  process.stderr.write(`token radar: the model wrote a board the gate refuses: ${issue}\n`);
  process.exit(1);
}

mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows: board })}\n`);
writeFileSync(join(out, 'data.js'), dataScript(radar));

function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}

copyFiles(join(here, 'dashboard'), join(out, 'dashboard'));
const shots = copyFiles(join(here, 'screenshots'), join(out, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`token radar: screenshots/ holds ${shots.length} images: hand in 3, the board, a detail view and a filtered view\n`);
  process.exit(1);
}
for (const name of shots) {
  if (!IMAGE_NAME.test(name)) {
    process.stderr.write(`token radar: screenshots/${name}: a name is letters, digits and . _ -, 1 to 128 characters\n`);
    process.exit(1);
  }
}

writeFileSync(join(out, 'dossier.json'), buildDossier(out, { text_max_bytes: TEXT_MAX_BYTES, screenshots: SCREENSHOT_CAPS, dashboard: { max_files: 400, max_bytes: 4_194_304 } }));

const v12 = radar.validation.proxy.find((m) => m.horizon === 12)!;
const v12in = radar.validation.inSample.find((m) => m.horizon === 12)!;
const wf = radar.validation.walkForward.find((m) => m.horizon === 12)!;
const wf1 = radar.validation.wfFold1.find((m) => m.horizon === 12)!;
const wfs = radar.validation.wfStress.find((m) => m.horizon === 12)!;
process.stdout.write(
  `token radar: ${snapshot.protocols.length} protocols, ${snapshot.watchlist.length} on the watchlist, ${board.length} rows scored\n` +
    `token radar: odds_12m HELD-OUT 10-fold AUC ${v12.auc.toFixed(3)} Brier ${v12.brier.toFixed(3)} ECE ${v12.ece.toFixed(3)} | IN-SAMPLE AUC ${v12in.auc.toFixed(3)} Brier ${v12in.brier.toFixed(3)} (basis labelled in dossier)\n` +
    `token radar: walk-forward fold2 (train <=2024, test 2025-2026) 12m AUC ${wf.auc.toFixed(3)} Brier ${wf.brier.toFixed(3)} | fold1 (test 2024) AUC ${wf1.auc.toFixed(3)} Brier ${wf1.brier.toFixed(3)} | band-shift stress AUC ${wfs.auc.toFixed(3)} Brier ${wfs.brier.toFixed(3)} (see cover) | WF value median x${radar.validation.wfValueMedian.toFixed(2)} (Huber x${radar.validation.wfValueHuber.toFixed(2)}, fold2 x${radar.validation.wfValueFold2.toFixed(2)}) | interval honesty ${radar.validation.intervalHonesty.toFixed(2)}\n` +
    `token radar: verdicts FARM ${radar.verdictCounts.FARM} WATCH ${radar.verdictCounts.WATCH} NEVER ${radar.verdictCounts.NEVER} | portfolio ${radar.portfolio.picks.length} picks, EV $${radar.portfolio.totalEv.toLocaleString('en-US')}\n` +
    `token radar: wrote ${join(out, 'board.json')}, ${join(out, 'data.js')}, ${join(out, 'dashboard')}, ${join(out, 'screenshots')} (${shots.length} images) and ${join(out, 'dossier.json')}\n`,
);
