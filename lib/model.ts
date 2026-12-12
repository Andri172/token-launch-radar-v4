// Token Radar v4 model — written fresh for this entry.
//
// Accounting first: every one of the 758 snapshot protocols lands in exactly
// one bucket — already-token (a token is recorded), set-aside (wrapped /
// staked / bridged / exchange / versioned products of a token that already
// trades), or ranked pre-token. 758 = 416 + 144 + 198 on this snapshot, and
// all 40 watchlist slugs sit inside the 198.
//
// Value model, two fitted halves, both learned from the snapshot itself:
//   1. Size curve: OLS of log10(market cap) on log10(TVL) over the token
//      protocols that report a market cap, plus a shrunk per-category
//      residual median. This prices a token *conditional on it existing*.
//   2. Token odds: logistic regression separating already-token from
//      pre-token protocols (same eligible universe) on log TVL, age with no
//      token, 7-day TVL growth, chain count and the category's smoothed
//      token rate. Cross-sectional odds, honestly labelled — not a launch
//      date prediction.
// Implied value = conditional value x 7-day momentum factor x token odds.
// Both halves are validated out-of-fold (deterministic 5-fold by slug hash)
// and the numbers are printed on the dashboard cover, not buried here.
//
// Farm plans are costed, not slogans: a category action template, the
// cheapest chain the protocol runs on (stated gas assumptions), a capital
// size, setup + 8 weekly touches, an explicit airdrop-share assumption
// (5% of implied value split over an estimated farmer count), and a
// net-per-hour verdict: farm / watch / skip.

export interface Protocol {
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
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: Protocol[];
  watchlist: string[];
}

const SET_ASIDE_CATEGORIES = new Set([
  'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking',
  'Restaked BTC', 'CEX',
]);
const VERSION_SUFFIX = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/;

export const hasToken = (p: Protocol): boolean => Boolean(p.gecko_id || p.symbol);

export function isSetAside(p: Protocol): boolean {
  return Boolean(
    (p.category && SET_ASIDE_CATEGORIES.has(p.category)) ||
    VERSION_SUFFIX.test(p.name) ||
    WRAPPED_WORD.test(p.name) ||
    EXCHANGE_PREFIX.test(p.name),
  );
}

const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));
const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
// Deterministic fold assignment: FNV-1a over the slug, no RNG state.
function foldOf(slug: string, folds: number): number {
  let h = 2166136261;
  for (let i = 0; i < slug.length; i++) {
    h ^= slug.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) % folds;
}

export function ageDays(p: Protocol, asOf: string): number | null {
  if (!p.listed_at) return null;
  const ms = Date.parse(asOf + 'T00:00:00Z') - Date.parse(p.listed_at + 'T00:00:00Z');
  return Math.max(0, Math.round(ms / 86400000));
}

// ---------------------------------------------------------- size curve
interface SizeCurve {
  intercept: number;
  slope: number;
  residSd: number;
  trainN: number;
  catAdj: Map<string, number>; // dex, shrunk toward 0
}

function fitSizeCurve(train: Protocol[]): SizeCurve {
  const pts = train.filter((p) => hasToken(p) && p.mcap_usd !== null && p.mcap_usd > 0);
  const xs = pts.map((p) => Math.log10(p.tvl_usd));
  const ys = pts.map((p) => Math.log10(p.mcap_usd as number));
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < xs.length; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) ** 2;
  }
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  const resid = pts.map((p, i) => ys[i] - (intercept + slope * xs[i]));
  const residSd = Math.sqrt(resid.reduce((a, r) => a + r * r, 0) / resid.length);
  const byCat = new Map<string, number[]>();
  pts.forEach((p, i) => {
    const key = p.category ?? 'Uncategorised';
    const arr = byCat.get(key) ?? [];
    arr.push(resid[i]);
    byCat.set(key, arr);
  });
  const catAdj = new Map<string, number>();
  for (const [cat, rs] of byCat) {
    // Shrink small categories hard toward the global curve; cap the move.
    const shrunk = median(rs) * (rs.length / (rs.length + 8));
    catAdj.set(cat, clamp(shrunk, -0.45, 0.45));
  }
  return { intercept, slope, residSd, trainN: pts.length, catAdj };
}

function conditionalValue(curve: SizeCurve, p: Protocol): { value: number; catMult: number } {
  const adj = curve.catAdj.get(p.category ?? 'Uncategorised') ?? 0;
  const logV = curve.intercept + curve.slope * Math.log10(p.tvl_usd) + adj;
  return { value: 10 ** logV, catMult: 10 ** adj };
}

// ---------------------------------------------------------- token odds
// Features, all snapshot figures: log TVL (and its square), age without a
// token (missing listing date is itself a signal: those are mostly old
// protocols), 7-day growth with separate down/up flags, chain count, an
// Ethereum-presence flag, and the category's smoothed token rate.
function features(p: Protocol, asOf: string, catRate: Map<string, number>): number[] {
  const age = ageDays(p, asOf);
  const ageYears = clamp(age === null ? 4 : age / 365, 0, 4);
  const chg = p.change_7d ?? 0;
  const logTvl = Math.log10(p.tvl_usd) - 8;
  return [
    logTvl,
    ageYears,
    age === null ? 1 : 0,
    clamp(chg, -25, 25) / 25,
    clamp(p.chains.length, 1, 8) / 4,
    catRate.get(p.category ?? 'Uncategorised') ?? 0.5,
    chg < -5 ? 1 : 0,
    chg > 5 ? 1 : 0,
    p.chains.length >= 5 ? 1 : 0,
    logTvl * logTvl,
    (ageYears * ageYears) / 4,
    p.chains.includes('Ethereum') ? 1 : 0,
  ];
}

function categoryRates(pool: Protocol[]): Map<string, number> {
  const tot = new Map<string, number>();
  const tok = new Map<string, number>();
  for (const p of pool) {
    const key = p.category ?? 'Uncategorised';
    tot.set(key, (tot.get(key) ?? 0) + 1);
    if (hasToken(p)) tok.set(key, (tok.get(key) ?? 0) + 1);
  }
  const rates = new Map<string, number>();
  // Laplace-style smoothing toward the pool base rate (prior weight 4).
  const base = pool.filter(hasToken).length / Math.max(1, pool.length);
  for (const [cat, n] of tot) rates.set(cat, ((tok.get(cat) ?? 0) + 6 * base) / (n + 6));
  return rates;
}

interface OddsModel { w: number[]; bias: number; catRate: Map<string, number> }

function fitOdds(pool: Protocol[], asOf: string): OddsModel {
  const catRate = categoryRates(pool);
  const X = pool.map((p) => features(p, asOf, catRate));
  const y = pool.map((p) => (hasToken(p) ? 1 : 0));
  const w = new Array(12).fill(0);
  let bias = 0;
  const lr = 0.35;
  const l2 = 0.004;
  for (let epoch = 0; epoch < 900; epoch++) {
    const gw = new Array(12).fill(0);
    let gb = 0;
    for (let i = 0; i < X.length; i++) {
      let z = bias;
      for (let j = 0; j < w.length; j++) z += w[j] * X[i][j];
      const pred = 1 / (1 + Math.exp(-z));
      const err = pred - y[i];
      for (let j = 0; j < w.length; j++) gw[j] += err * X[i][j];
      gb += err;
    }
    for (let j = 0; j < w.length; j++) w[j] -= lr * (gw[j] / X.length + l2 * w[j]);
    bias -= lr * (gb / X.length);
  }
  return { w, bias, catRate };
}

function tokenOdds(model: OddsModel, p: Protocol, asOf: string): number {
  const x = features(p, asOf, model.catRate);
  let z = model.bias;
  for (let j = 0; j < model.w.length; j++) z += model.w[j] * x[j];
  return clamp(1 / (1 + Math.exp(-z)), 0.02, 0.97);
}

// ---------------------------------------------------------- validation
function auc(scored: { score: number; y: number }[]): number {
  const pos = scored.filter((s) => s.y === 1).map((s) => s.score);
  const neg = scored.filter((s) => s.y === 0).map((s) => s.score);
  let wins = 0;
  for (const a of pos) for (const b of neg) wins += a > b ? 1 : a === b ? 0.5 : 0;
  return wins / (pos.length * neg.length);
}

export interface Validation {
  oddsAuc: number;
  oddsBrier: number;
  oddsN: number;
  valueTrainN: number;
  valueMedianDexErr: number;
  valueWithin3x: number;
  slope: number;
  intercept: number;
  residSd: number;
  weights: number[];
}

function validate(snapshot: Snapshot, eligible: Protocol[]): Validation {
  const FOLDS = 5;
  const oddsScored: { score: number; y: number }[] = [];
  let brier = 0;
  const dexErr: number[] = [];
  for (let f = 0; f < FOLDS; f++) {
    const train = eligible.filter((p) => foldOf(p.slug, FOLDS) !== f);
    const test = eligible.filter((p) => foldOf(p.slug, FOLDS) === f);
    const odds = fitOdds(train, snapshot.as_of);
    for (const p of test) {
      const score = tokenOdds(odds, p, snapshot.as_of);
      const y = hasToken(p) ? 1 : 0;
      oddsScored.push({ score, y });
      brier += (score - y) ** 2;
    }
    const curve = fitSizeCurve(train);
    for (const p of test) {
      if (hasToken(p) && p.mcap_usd !== null && p.mcap_usd > 0) {
        const { value } = conditionalValue(curve, p);
        dexErr.push(Math.abs(Math.log10(value) - Math.log10(p.mcap_usd)));
      }
    }
  }
  const fullCurve = fitSizeCurve(eligible);
  const fullOdds = fitOdds(eligible, snapshot.as_of);
  return {
    oddsAuc: auc(oddsScored),
    oddsBrier: brier / oddsScored.length,
    oddsN: oddsScored.length,
    valueTrainN: fullCurve.trainN,
    valueMedianDexErr: median(dexErr),
    valueWithin3x: dexErr.filter((e) => e <= Math.log10(3)).length / dexErr.length,
    slope: fullCurve.slope,
    intercept: fullCurve.intercept,
    residSd: fullCurve.residSd,
    weights: fullOdds.w,
  };
}

// ---------------------------------------------------------- farm plans
// Stated gas assumption per transaction, USD, cheapest-first. Chains not
// listed price at the default. These are planning assumptions, printed on
// the dashboard, not live quotes.
export const CHAIN_TX_USD: Record<string, number> = {
  Base: 0.04, Arbitrum: 0.06, Optimism: 0.05, Binance: 0.08, Polygon: 0.03,
  Solana: 0.01, Avalanche: 0.05, Berachain: 0.05, Monad: 0.03, Plasma: 0.04,
  Ink: 0.04, Sui: 0.02, Stellar: 0.01, Flare: 0.03, Tron: 0.4, Ethereum: 2.4,
  Bitcoin: 1.8, Hyperliquid: 0.05, 'Hyperliquid L1': 0.05,
};
const DEFAULT_TX_USD = 0.25;

export function cheapestChain(chains: string[]): { chain: string; txUsd: number } {
  let best = { chain: chains[0] ?? 'Ethereum', txUsd: Number.POSITIVE_INFINITY };
  for (const c of chains) {
    const cost = CHAIN_TX_USD[c] ?? DEFAULT_TX_USD;
    if (cost < best.txUsd) best = { chain: c, txUsd: cost };
  }
  return best;
}

// One concrete action per category family: [verb phrase, setup txs, weekly txs].
const CATEGORY_ACTION: Record<string, [string, number, number]> = {
  'Risk Curators': ['deposit into a curated vault and hold the vault share', 2, 1],
  'Onchain Capital Allocator': ['deposit into an allocator vault and keep the receipt token', 2, 1],
  'Yield Aggregator': ['deposit into a yield vault and auto-compound weekly', 2, 1],
  Yield: ['supply to a yield pool and claim/re-stake rewards weekly', 2, 1],
  Lending: ['supply collateral, borrow a small stablecoin loop, repay weekly', 3, 1],
  'Uncollateralized Lending': ['supply to a lending pool and keep utilisation exposure', 2, 1],
  Dexs: ['swap weekly and add LP to a core pair, rebalance monthly', 3, 1],
  Derivatives: ['open a small hedged perp position and trade weekly volume', 3, 2],
  'Interest Rate Derivatives': ['trade rate markets weekly with a small hedged position', 3, 1],
  CDP: ['mint the stablecoin against collateral and hold a balance', 2, 1],
  'CDP Manager': ['open a managed CDP position and keep it topped up', 2, 1],
  'Dual-Token Stablecoin': ['hold both stablecoin tranches and mint/redeem monthly', 2, 1],
  'Stablecoin Wrapper': ['wrap stablecoins and hold the wrapped balance', 2, 1],
  RWA: ['mint/hold the tokenised asset and complete any KYC gate early', 2, 1],
  Restaking: ['restake and delegate to an operator, claim points weekly', 3, 1],
  'Collateral Markets': ['restake collateral and delegate to a network operator', 3, 1],
  'Staking Pool': ['stake into the pool and compound rewards weekly', 2, 1],
  'Liquidity Manager': ['deposit into a managed LP vault and rebalance monthly', 2, 1],
  'Leveraged Farming': ['open a leveraged farm position at conservative leverage', 3, 1],
  Farm: ['stake LP in the farm and harvest/re-stake weekly', 3, 1],
  'Basis Trading': ['hold the basis-trade vault share and top up monthly', 2, 1],
  CeDeFi: ['deposit to the CeDeFi earn product and hold the balance', 2, 1],
  Chain: ['bridge in, use native apps weekly, hold a gas balance', 3, 2],
  'Anchor BTC': ['mint the BTC wrapper and use it in one lending market', 3, 1],
  'Decentralized BTC': ['mint/hold the decentralised BTC and lend it out', 3, 1],
  'Prediction Market': ['trade weekly markets with small tickets, keep a streak', 2, 2],
  Insurance: ['buy cover or underwrite a small policy and renew monthly', 2, 1],
  Payments: ['route a small weekly payment through the network', 1, 1],
  'Governance Incentives': ['deposit and vote in every governance round', 2, 1],
  'Crypto Card Issuer': ['load the card and make small weekly spends', 1, 1],
  Indexes: ['buy and hold the index token, rebalance monthly', 2, 1],
  'Cross Chain Bridge': ['bridge a small amount monthly on the cheapest route', 2, 1],
};
const DEFAULT_ACTION: [string, number, number] = ['deposit a small balance and transact weekly', 2, 1];

export interface FarmPlan {
  steps: string[];
  capitalUsd: number;
  costUsd: number;
  minutes: number;
  expectedUsd: number;
  netPerHour: number;
  verdict: 'FARM' | 'WATCH' | 'SKIP';
  chain: string;
  txUsd: number;
}

const money = (x: number): string =>
  x >= 1000 ? '$' + Math.round(x).toLocaleString('en-US') : '$' + x.toFixed(x < 10 ? 2 : 0);

function farmPlan(p: Protocol, implied: number, odds: number): FarmPlan {
  const [action, setupTxs, weeklyTxs] = CATEGORY_ACTION[p.category ?? ''] ?? DEFAULT_ACTION;
  const { chain, txUsd } = cheapestChain(p.chains);
  // Capital sized to be visible but not heroic: $250 floor, $5,000 cap.
  const capitalUsd = Math.round(clamp(p.tvl_usd / 400000, 250, 5000) / 50) * 50;
  const weeks = 8;
  const txCount = setupTxs + weeklyTxs * weeks;
  const gasUsd = txCount * txUsd;
  // Opportunity cost of locked capital: 5% APR over the 8-week window.
  const carryUsd = capitalUsd * 0.05 * (weeks / 52);
  const costUsd = gasUsd + carryUsd;
  const minutes = 25 + weeks * 6;
  // Stated airdrop assumption: 5% of implied value to farmers, split over
  // an estimated farmer count that grows with TVL. Deliberately ungenerous.
  const farmers = clamp(p.tvl_usd / 8000, 8000, 400000);
  const expectedUsd = (implied * 0.05) / farmers;
  const netPerHour = (expectedUsd - costUsd) / (minutes / 60);
  const verdict: FarmPlan['verdict'] =
    netPerHour >= 10 && odds >= 0.18 ? 'FARM' : netPerHour >= 0 || odds >= 0.35 ? 'WATCH' : 'SKIP';
  const steps = [
    `Bridge ${money(capitalUsd)} to ${chain} (cheapest of its ${p.chains.length} chain${p.chains.length === 1 ? '' : 's'} at ~${money(txUsd)}/tx assumed) and keep a small gas buffer; ~15 min, ~${money(txUsd * 2)} in fees.`,
    `On ${p.name} (${p.category ?? 'uncategorised'}): ${action}. Setup is ${setupTxs} transactions, about 10 min and ~${money(setupTxs * txUsd)} gas at the assumed rate.`,
    `Stay active 8 weeks: ${weeklyTxs} transaction${weeklyTxs === 1 ? '' : 's'} a week (~6 min/week), never fully withdraw — snapshots usually reward duration, not a single deposit.`,
    `Total plan cost ~${money(costUsd)} (${txCount} txs gas ${money(gasUsd)} + capital carry ${money(carryUsd)} at 5% APR) and ~${minutes} min of attention over 8 weeks.`,
    `Payoff maths, stated plainly: if 5% of the ${money(implied)} implied value reaches ~${Math.round(farmers).toLocaleString('en-US')} farmers, expect ~${money(expectedUsd)} — net ${money(netPerHour)}/hour, verdict ${verdict}. Re-check if TVL moves 25%+.`,
  ];
  return { steps, capitalUsd, costUsd, minutes, expectedUsd, netPerHour, verdict, chain, txUsd };
}

// ---------------------------------------------------------- board
export interface Row {
  rank: number;
  slug: string;
  name: string;
  category: string;
  chains: string[];
  tvlUsd: number;
  change7d: number | null;
  ageDays: number | null;
  watchlist: boolean;
  odds: number;
  conditionalUsd: number;
  catMult: number;
  momentumMult: number;
  impliedUsd: number;
  rankLo: number;
  rankHi: number;
  farm: FarmPlan;
}

export interface Radar {
  asOf: string;
  total: number;
  alreadyToken: number;
  setAside: number;
  ranked: number;
  watchlistTotal: number;
  watchlistCovered: number;
  validation: Validation;
  rows: Row[];
  tokenExamples: { name: string; symbol: string; mcapUsd: number | null; tvlUsd: number }[];
  setAsideExamples: string[];
}

export function buildRadar(snapshot: Snapshot): Radar {
  const watch = new Set(snapshot.watchlist);
  const already = snapshot.protocols.filter(hasToken);
  const preToken = snapshot.protocols.filter((p) => !hasToken(p));
  const setAside = preToken.filter(isSetAside);
  const rankedPool = preToken.filter((p) => !isSetAside(p));
  const eligible = snapshot.protocols.filter((p) => !isSetAside(p));

  const curve = fitSizeCurve(eligible);
  const oddsModel = fitOdds(eligible, snapshot.as_of);
  const validation = validate(snapshot, eligible);

  const scored = rankedPool.map((p) => {
    const { value, catMult } = conditionalValue(curve, p);
    const momentumMult = Math.exp(0.008 * clamp(p.change_7d ?? 0, -30, 30));
    const odds = tokenOdds(oddsModel, p, snapshot.as_of);
    const implied = Math.max(1000, Math.round(value * momentumMult * odds));
    return { p, conditional: value, catMult, momentumMult, odds, implied };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : 1));
  // Monotone guard: rounding must never let a lower rank out-value a higher.
  for (let i = 1; i < scored.length; i++) {
    if (scored[i].implied > scored[i - 1].implied) scored[i].implied = scored[i - 1].implied;
  }
  // Rank band from the size curve's residual spread: where this row would
  // sit if its value moved by +/- half a residual standard deviation.
  const band = 10 ** (curve.residSd / 2);
  const rows: Row[] = scored.map((s, i) => {
    const hiVal = s.implied * band;
    const loVal = s.implied / band;
    const rankLo = 1 + scored.filter((o) => o.implied > hiVal).length;
    const rankHi = scored.filter((o) => o.implied >= loVal).length;
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category ?? 'Uncategorised',
      chains: s.p.chains,
      tvlUsd: s.p.tvl_usd,
      change7d: s.p.change_7d,
      ageDays: ageDays(s.p, snapshot.as_of),
      watchlist: watch.has(s.p.slug),
      odds: s.odds,
      conditionalUsd: Math.round(s.conditional),
      catMult: s.catMult,
      momentumMult: s.momentumMult,
      impliedUsd: s.implied,
      rankLo,
      rankHi: Math.max(rankHi, i + 1),
      farm: farmPlan(s.p, s.implied, s.odds),
    };
  });

  return {
    asOf: snapshot.as_of,
    total: snapshot.protocols.length,
    alreadyToken: already.length,
    setAside: setAside.length,
    ranked: rows.length,
    watchlistTotal: snapshot.watchlist.length,
    watchlistCovered: rows.filter((r) => r.watchlist).length,
    validation,
    rows,
    tokenExamples: eligible.filter(hasToken)
      .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0))
      .slice(0, 4)
      .map((p) => ({ name: p.name, symbol: p.symbol ?? '', mcapUsd: p.mcap_usd, tvlUsd: p.tvl_usd })),
    setAsideExamples: setAside.slice(0, 5).map((p) => p.name),
  };
}
