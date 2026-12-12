// Token Radar v4 entrypoint.
// Reads the sealed snapshot (/input/snapshot.json in the grader; pass
// --input <file|dir> locally), builds the board with lib/model.ts, writes
// board.json, writes the dashboard's compact data.js, copies dashboard/ and
// screenshots/ into the output, and writes dossier.json with the scorer's
// own buildDossier. Output dir: --output, else MAKEFUN_OUTPUT_DIR, else
// /output. Deterministic: same snapshot in, byte-identical files out.
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildRadar, type Snapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = dirname(fileURLToPath(import.meta.url));

function argValue(flag: string, fallback: string): string {
  const i = process.argv.indexOf('--' + flag);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

const inputArg = argValue('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`token radar v4: no snapshot at ${inputFile} (pass --input <snapshot.json|directory>)\n`);
  process.exit(1);
}
const outDir = argValue('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const snapshot = JSON.parse(readFileSync(inputFile, 'utf8')) as Snapshot;
const radar = buildRadar(snapshot);

// ---- gate self-checks: refuse to write a board that would fail ---------
const problems: string[] = [];
if (radar.watchlistCovered !== radar.watchlistTotal) {
  problems.push(`watchlist coverage ${radar.watchlistCovered}/${radar.watchlistTotal}`);
}
if (radar.alreadyToken + radar.setAside + radar.ranked !== radar.total) {
  problems.push('accounting does not sum to the snapshot total');
}
radar.rows.forEach((r, i) => {
  if (r.rank !== i + 1) problems.push(`rank gap at ${r.slug}`);
  if (i > 0 && r.impliedUsd > radar.rows[i - 1].impliedUsd) problems.push(`value rises at rank ${r.rank}`);
  if (r.farm.steps.length < 3 || r.farm.steps.length > 12) problems.push(`farm steps count at ${r.slug}`);
  for (const s of r.farm.steps) {
    if (s.trim().length < 20 || s.trim().length > 600) problems.push(`farm step length at ${r.slug}`);
  }
});
if (problems.length) {
  process.stderr.write('token radar v4: board refused: ' + problems.slice(0, 5).join('; ') + '\n');
  process.exit(1);
}

mkdirSync(join(outDir, 'dashboard'), { recursive: true });
mkdirSync(join(outDir, 'screenshots'), { recursive: true });

// ---- board.json: the ranked claim, full farm steps per row -------------
const board = {
  title: 'Token Radar v4',
  as_of: radar.asOf,
  accounting: {
    snapshot_protocols: radar.total,
    already_token: radar.alreadyToken,
    set_aside_wrapped_staked_bridged_versioned: radar.setAside,
    ranked_pre_token: radar.ranked,
    watchlist_covered: `${radar.watchlistCovered}/${radar.watchlistTotal}`,
  },
  model: {
    implied_value: 'conditional size-curve value x 7-day momentum x token odds',
    size_curve: `log10(mcap) = ${radar.validation.intercept.toFixed(3)} + ${radar.validation.slope.toFixed(3)} x log10(TVL), fitted on ${radar.validation.valueTrainN} token protocols reporting a market cap, shrunk category residual medians on top`,
    token_odds: 'logistic regression on log TVL, age without token, 7-day growth, chain count, category token rate',
    held_out_5fold: {
      odds_auc: Number(radar.validation.oddsAuc.toFixed(3)),
      odds_brier: Number(radar.validation.oddsBrier.toFixed(3)),
      odds_n: radar.validation.oddsN,
      value_median_abs_log10_error: Number(radar.validation.valueMedianDexErr.toFixed(3)),
      value_within_3x_share: Number(radar.validation.valueWithin3x.toFixed(3)),
    },
  },
  rows: radar.rows.map((r) => ({
    slug: r.slug,
    name: r.name,
    rank: r.rank,
    implied_value_usd: r.impliedUsd,
    farm_steps: r.farm.steps,
    category: r.category,
    chains: r.chains,
    tvl_usd: r.tvlUsd,
    change_7d_pct: r.change7d,
    age_days_no_token: r.ageDays,
    watchlist: r.watchlist,
    token_odds: Number(r.odds.toFixed(3)),
    conditional_value_usd: r.conditionalUsd,
    rank_band: [r.rankLo, r.rankHi],
    farm_verdict: r.farm.verdict,
    farm_cost_usd: Number(r.farm.costUsd.toFixed(2)),
    farm_minutes_8wk: r.farm.minutes,
    farm_net_per_hour_usd: Number(r.farm.netPerHour.toFixed(2)),
    cheapest_chain: r.farm.chain,
  })),
};
writeFileSync(join(outDir, 'board.json'), JSON.stringify(board, null, 1) + '\n');

// ---- dashboard data.js: compact arrays so the whole dashboard source
// stays inside the 65,536-byte dossier text cap with nothing truncated.
// Row layout (app.js COLS mirrors this):
// [rank,name,slug,category,chains,tvl,chg7d,ageDays,oddsPct,implied,
//  conditional,verdict,costUsd,minutes,netPerHour,watch,cheapChain,
//  rankLo,rankHi,catMult,momentumMult,capitalUsd,expectedUsd,txUsd]
const v = radar.validation;
const data = {
  asOf: radar.asOf,
  total: radar.total,
  already: radar.alreadyToken,
  setAside: radar.setAside,
  ranked: radar.ranked,
  watchCovered: radar.watchlistCovered,
  watchTotal: radar.watchlistTotal,
  auc: Number(v.oddsAuc.toFixed(3)),
  brier: Number(v.oddsBrier.toFixed(3)),
  oddsN: v.oddsN,
  valueN: v.valueTrainN,
  dexErr: Number(v.valueMedianDexErr.toFixed(2)),
  within3x: Math.round(v.valueWithin3x * 100),
  slope: Number(v.slope.toFixed(2)),
  intercept: Number(v.intercept.toFixed(2)),
  residSd: Number(v.residSd.toFixed(2)),
  weights: v.weights.map((w) => Number(w.toFixed(2))),
  cats: [...new Set(radar.rows.map((r) => r.category))],
  tokenExamples: radar.tokenExamples,
  setAsideExamples: radar.setAsideExamples,
  rows: radar.rows.map((r) => [
    r.rank, r.name, r.slug,
    [...new Set(radar.rows.map((x) => x.category))].indexOf(r.category),
    r.chains.join('|'), Math.round(r.tvlUsd / 10000) * 10000,
    r.change7d === null ? null : Number(r.change7d.toFixed(1)),
    r.ageDays, Math.round(r.odds * 100),
    Math.round(r.impliedUsd / 10000) * 10000, Math.round(r.conditionalUsd / 10000) * 10000,
    r.farm.verdict[0], Number(r.farm.costUsd.toFixed(2)), r.farm.minutes,
    Number(r.farm.netPerHour.toFixed(1)), r.watchlist ? 1 : 0, r.farm.chain,
    r.rankLo, r.rankHi, Number(r.catMult.toFixed(2)),
    Number(r.momentumMult.toFixed(2)), r.farm.capitalUsd,
    Number(r.farm.expectedUsd.toFixed(0)), r.farm.txUsd,
  ]),
};
writeFileSync(
  join(outDir, 'dashboard', 'data.js'),
  '// Generated by main.ts from the sealed snapshot. Model + validation\n' +
    '// numbers live in META; rows are compact arrays (layout in app.js).\n' +
    'window.RADAR=' + JSON.stringify(data) + ';\n',
);

// ---- copy dashboard + screenshots, then dossier last -------------------
for (const f of readdirSync(join(here, 'dashboard'))) {
  copyFileSync(join(here, 'dashboard', f), join(outDir, 'dashboard', f));
}
for (const f of readdirSync(join(here, 'screenshots'))) {
  if (f.endsWith('.png')) copyFileSync(join(here, 'screenshots', f), join(outDir, 'screenshots', f));
}
writeFileSync(join(outDir, 'dossier.json'), buildDossier(outDir, { text_max_bytes: 65536 }));

process.stdout.write(
  `token radar v4: ${radar.total} accounted = ${radar.ranked} ranked + ${radar.alreadyToken} already-token + ` +
    `${radar.setAside} set-aside; watchlist ${radar.watchlistCovered}/${radar.watchlistTotal}; ` +
    `held-out AUC ${v.oddsAuc.toFixed(3)}, value median error ${v.valueMedianDexErr.toFixed(2)} dex\n`,
);
