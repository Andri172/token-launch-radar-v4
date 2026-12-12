# token-launch-radar-v4

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Andri172/token-launch-radar-v4/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Andri172/token-launch-radar-v4/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

**758 accounted, 198 ranked by fitted value × held-out-tested odds, integrity
strip, costed farm verdicts with net-per-hour.**

A token-launch radar for the make.fun Token Radar competition
(`token-radar-01`), built fresh for v4. It reads the sealed DefiLlama
snapshot, accounts for every one of its 758 protocols exactly once, and
ranks the 198 pre-token protocols by an implied value whose every input is
a snapshot figure.

## Accounting (the integrity strip)

| Bucket | Count | Rule |
| --- | ---: | --- |
| Ranked pre-token | 198 | no token recorded, not a wrapped/staked/bridged/versioned product |
| Already-token | 416 | a token is recorded — separated out, never ranked |
| Set aside | 144 | wrapped / staked / bridged / exchange / versioned products of tokens that already trade |
| **Total** | **758** | each protocol in exactly one bucket |

All 40 watchlist slugs are inside the 198 ranked rows (40/40).

## Value model

```
implied value = conditional value × 7-day momentum × token odds
```

- **Conditional value** prices the token *if it existed*: a size curve
  `log10(mcap) = 3.96 + 0.39·log10(TVL)` fitted on the 92 eligible token
  protocols that report a market cap, plus shrunk per-category residual
  medians. Held-out (deterministic 5-fold by slug): median absolute error
  0.56 dex, 48% of predictions within 3×.
- **Token odds** are a logistic regression separating already-token from
  pre-token protocols in the same eligible universe (442 protocols) on log
  TVL, age with no token (a missing listing date is itself a feature),
  7-day TVL growth with up/down flags, chain count, Ethereum presence and
  the category's smoothed token rate. Held-out 5-fold: AUC 0.797,
  Brier 0.183. These are cross-sectional odds, honestly labelled — not a
  launch-date prediction.
- **Momentum** is `exp(0.008 × clamp(change_7d, −30, +30))`.
- Each row also carries a **rank band** from the size curve's residual
  spread (±½σ), shown in the detail view.

No hardcoded protocol names anywhere in the model.

## Farm plans

Every ranked row gets a costed plan, not a slogan: a category-specific
action, the cheapest chain the protocol runs on (stated per-transaction gas
assumptions), a capital size ($250–$5,000), setup plus 8 weekly touches,
total dollar cost including capital carry at 5% APR, minutes of attention,
an expected share under a stated assumption (5% of implied value split over
an estimated farmer count), and a **net-per-hour verdict**:
FARM (69 rows) / WATCH (110) / SKIP (19).

## Dashboard

Dark, dense, sortable by every column; filter by search, chain, category,
verdict, or watchlist-only; click any row for its detail view (value
decomposition with the actual inputs, sensitivity, snapshot inputs, the
numbered farm plan, category peers). Views are hash-addressable, e.g.
`#detail=polymarket-international` or `#chain=Base&verdict=FARM&sort=14`.
The whole dashboard source (HTML + CSS + JS + generated `data.js`) is
about 61.7 KB, inside the 65,536-byte dossier cap with nothing truncated,
and references no network address.

## Run

```sh
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json
```

In the grader it reads `/input/snapshot.json` and writes `/output/`
(`board.json`, `dashboard/` including generated `data.js`, `screenshots/`,
`dossier.json` via `vendor/makefun-board.ts`). Node standard library only;
deterministic — the same snapshot produces byte-identical output, and the
program refuses to write a board that fails its own gate checks (watchlist
coverage, accounting sum, ranks 1..198, monotone values, farm-step shape).

Implied value is this radar's own claim, not a price prediction and not a
promise that any token launches.
