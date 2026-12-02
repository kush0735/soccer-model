# Soccer model — Python backtest of the Google Sheets model

This repo tests the Google Sheets soccer model (Apps Script v1.8) against two full test seasons, **2024-25 and 2025-26**. It covers EPL, Bundesliga, Serie A, Ligue 1 and La Liga, about 3,500 games. It also tests a machine-learning layer built on top of the model.

The goal is to answer one question with data before anything in the sheet changes: **does the sheet's model have an edge?**

## Short answer

| | Verdict |
|---|---|
| **Sheets model (as is)** | **No edge.** Its probabilities are slightly *worse* than Pinnacle's opening line. Mixing them into the market price (`wModel` 0.35) makes the market price worse, not better. Logged picks lost money at Bet365 (−6.8% ROI). They also lost to the closing line: average CLV −1.1%, and only 36% of bets got a better price than the close. |
| **Sheets model (re-tuned settings)** | Slightly closer to the market, but still **no reliable edge**. CLV is +0.6% at Bet365. |
| **ML: predicted closing line** *(new)* | **The only signal that held up out of sample.** It predicts where Pinnacle's line will move between the opening and the closing price, then bets the side the line is heading toward. Test seasons: **+4.1% CLV, 69% of bets beat the close** at Bet365 (t = 3.7). With the best price across books: **+3.3% CLV, +5.8% ROI over 1,013 bets**. |

> **Why CLV and not ROI?** Over 2 seasons a single book only produces 50–100 bets. The ROI 90% interval on that is roughly ±25%, so profit numbers alone can't separate skill from luck. Beating the closing price is the standard proof of a real edge, and it shows up much sooner (see the t-stats).

![CLV by strategy](reports/figures/clv_test.png)

![Cumulative profit](reports/figures/profit_test.png)

## How the backtest works

**Data.** Data comes from football-data.co.uk season files for 2016-17 to 2025-26 (`data/raw/`), with 17,937 games in total. Every game has three sets of prices:

- **Opening price:** Pinnacle, collected Friday for weekend games and Tuesday for midweek games. This is about when the sheet runs and you bet.
- **Closing price:** Pinnacle's last price before kickoff. This is the benchmark the bets are judged against.
- **Book prices:** Bet365, collected at the same time as the opening price. Bet365 stands in for DraftKings, FanDuel and BetMGM. The **best price across ~40 books** is also kept, with stale quotes more than 10% above Pinnacle removed.

**No look-ahead.** On every match day the model is refit using only results from at least 2 days before kickoff. The ML models are retrained before each season on earlier seasons only.

**Tune vs test.** Every setting and threshold was chosen on **2021-22 to 2023-24** (the tune seasons). It was then applied once, unchanged, to **2024-25 and 2025-26** (the test seasons). Only test numbers are headlined.

**Exact replica of the sheet.** `src/socmod/sheets_model.py` mirrors `fitLeague_`, `expectedGoals_`, `totalBias_` and `scoreBet_` line for line. That includes the market ratings, the performance ratings (shot-xG), the upcoming-game snapshots with each game left out of its own fit, the totals self-correction, the 0–10 score, and the BET/LEAN/listing rules used by `logPicks_`.

**Bets.** Flat 1 unit per bet. Asian handicap quarter lines are settled as two half-bets. **CLV** is the expected value of the price you took, judged by Pinnacle's closing no-vig probability.

## Results (test seasons 2024-25 and 2025-26)

### 1. How accurate are the projections?

Log loss: lower is better. The market is the bar to beat.

| 1X2 log loss | Sheets model | Sheets blended 0.35 | ML outcome | Pinnacle open | Pinnacle close |
|---|---|---|---|---|---|
| Tune seasons | 0.9748 | 0.9707 | 0.9697 | 0.9698 | 0.9677 |
| **Test seasons** | **0.9766** | **0.9716** | **0.9700** | **0.9705** | **0.9688** |

- **The sheet's model is worse than the opening line** in both periods. Over the tune and test seasons combined, the bootstrap probability that it beats the line is 0%.
- **Blending it in at 0.35 makes the market price worse.** A significance test finds the best weight on the model is **0**: the coefficient is −0.19 ± 0.20.
- **Same for Over/Under 2.5:** model 0.6735 vs open 0.6723.

How close the sheet's goal projections are to Pinnacle's closing line (mean absolute error, in goals):

| | Supremacy | Total |
|---|---|---|
| Sheets model (current settings) | 0.166 | 0.119 |
| Sheets model (re-tuned settings) | 0.160 | 0.113 |
| Pinnacle opening line (reference) | 0.103 | 0.095 |

### 2. Can anything see the line move coming?

The market moves from the opening price to the closing price for a reason: news and sharp money. A model that predicts that move bets at the opening price into a line about to move its way.

| Predicts the open → close move (test) | Totals: correlation (t) | Supremacy: correlation (t) |
|---|---|---|
| Sheets model minus market | 0.09 (4.6) | −0.01 (−0.3) |
| **ML move model** | **0.27 (15.6)** | **0.15 (8.1)** |

![Move calibration](reports/figures/move_calibration.png)

The ML move predictions are well calibrated: a predicted +0.05-goal move really averages about +0.05 goals.

**What drives the moves** (feature importance):
1. **Bet365 vs Pinnacle disagreement on Over/Under.** When the retail book differs from the sharp book, Pinnacle usually moves toward it.
2. **Each team's recent line moves**, over the last 5 and 10 games. Steam on a team keeps going.
3. **The sheet's own model vs the market.** It is a useful *input*, even though it is a poor stand-alone bettor.

### 3. Betting results

Flat 1u bets. The 90% interval comes from resampling games (bootstrap).

| Strategy (test seasons) | Bets | ROI [90% CI] | Avg CLV | Beat close |
|---|---|---|---|---|
| **@ Bet365** | | | | |
| Sheets model, as is (sheet's pick rules) | 67 | −6.8% [−30%, +17%] | −1.1% | 36% |
| Sheets model, re-tuned settings | 62 | −3.0% [−26%, +19%] | +0.6% | 45% |
| No model: bet when Bet365 beats Pinnacle's fair price by 2%+ | 49 | −10.2% [−45%, +26%] | +1.2% | 61% |
| ML outcome model, EV ≥ 2% | 425 | +0.9% [−11%, +13%] | −1.9% | 40% |
| **ML predicted closing line, EV ≥ 2%** | **95** | −2.6% [−27%, +24%] | **+4.1%** | **69%** |
| **@ best price across books** | | | | |
| Sheets model, as is | 360 | −0.6% [−11%, +10%] | −0.1% | 48% |
| No model: Pinnacle fair, EV ≥ 2% | 479 | +7.3% [−3%, +18%] | +3.0% | 75% |
| **ML predicted closing line, EV ≥ 2%** | **1,013** | **+5.8% [−1%, +13%]** | **+3.3%** | **71%** |

Things to notice:

- **The ML outcome model makes money but loses to the close (−1.9% CLV).** That points to luck rather than skill, so I would not use it for picks.
- **At similar volume, the predicted-closing-line strategy adds about 1 point of CLV over plain line-shopping against Pinnacle.** Pinnacle-fair at EV ≥ 1% gives 1,106 bets at +2.3% CLV; the ML at EV ≥ 2% gives 1,013 bets at +3.3%.
- **By market at Bet365:** totals are the strongest. CLV is +7.0% and 87% of bets beat the close, though there are only 30 bets.
- **Moneyline picks lean to longshots** (average odds 5.0 at Bet365), so the profit line swings a lot.
- **Both test seasons are positive on CLV:** +4.3% and +3.8% at Bet365; +3.4% and +2.7% at the best price.

Every number, including the by-league and by-season splits, is in [`reports/results.json`](reports/results.json).

## What to change in the Google Sheet

These are in priority order. Items 1-3 are now applied in sheet v2.0.

1. **Stop trusting the model's probabilities for value.**
   - Today the score blends 35% model with 65% Pinnacle. The data says the model's share should be ~0%.
   - **Simplest fix:** set `wModel` to 0. The sheet then flags bets where a US book beats Pinnacle's fair price, which gave +1.2% CLV at Bet365 and +3.0% at the best price.
2. **Add a "predicted closing line" layer (v2.0) and score bets against it instead of today's blend.** It needs three inputs, and the sheet already has the data for all of them:
   - the DraftKings/FanDuel vs Pinnacle gap on each market (the Odds API pull already has both);
   - each team's last 5 and 10 open → close moves (the football-data CSVs the sheet downloads include both opening `PSH` and closing `PSCH` prices);
   - the sheet's current model-minus-market gap.

   A simple linear version of this (ridge regression) catches about 70% of the ML model's signal on totals. It could run in Apps Script, or the full tree model could be exported to JSON.
3. **Apply the re-tuned rating settings.** They were found on the tune seasons and lowered the error to the closing line on the test seasons too (total error 0.284 → 0.272):
   - `hlMr` 90 → **60**
   - `hlFast` 20 → **10**
   - `mixFast` 4 → **8**
   - `kMr` 0.1 → **0.03**
   - `hlPr` 60 → **30**
   - `summerGap` 120 → **45**
   - `alpha` 0.7 → **0.4**

   Leave `snapWeight` as is. This backtest can only rebuild 3-day-old Friday snapshots, not the sheet's live 14-day feed, so it can't judge that setting fairly.
4. **Focus on totals first.** That is where line moves were most predictable and CLV was highest.
5. **Track CLV as the main health metric** on the results tabs. It reaches significance within ~100 bets; ROI needs thousands.

## v2.0 in the sheet (built from this repo)

`scripts/build_v2.py` trains the version that now runs inside the sheet. It uses two small LightGBM models (303 and 92 trees, 7 leaves each) that predict how far the line moves between the open and the close: one for total goals, one for goal supremacy. They only use inputs the sheet can compute itself:

- Pinnacle and Bet365 prices from football-data's `fixtures.csv`;
- the sheet's own projection;
- each team's last 5 and 10 open → close moves.

The trees are exported to JSON (`models/v2_model.json`), and `apps_script/` evaluates them. A parity test checks that the Python export reproduces LightGBM's predictions to within 2e-6.

Walk-forward results for this compact sheet version (EV ≥ 2%, test seasons):

| | Bets | ROI [90% CI] | Avg CLV | Beat close |
|---|---|---|---|---|
| @ Bet365 | 79 | +17.5% [−15%, +56%] | +3.7% | 68% |
| @ Bet365, EV ≥ 3% | 46 | +26.2% [−20%, +78%] | +5.4% | 80% |
| @ best price | 759 | +9.1% [+2%, +17%] | +3.5% | 73% |

How well it predicts the line move (correlation with the actual move):

| Season | Totals | Supremacy |
|---|---|---|
| 2024-25 | 0.29 | 0.11 |
| 2025-26 | 0.26 | 0.08 |

## Caveats

- **Bet365 is a stand-in for DraftKings/FanDuel/BetMGM.** US books may be sharper or slower; real CLV could differ.
- **"Opening" means football-data's Friday/Tuesday snapshot,** not the true first line. The edge at the exact time you bet will differ.
- **"Best price across books" assumes access to ~40 books and exchanges.** That's an upper bound, not something a US bettor can actually do.
- **No lineups, injuries or news are used.** That is a big part of why the line moves, and why a ratings model alone can't beat the close.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_all.py          # ~15 min (tuning is most of it): data -> Sheets walk-forward -> tuning -> ML -> report
pytest -q tests
```

| Path | What it is |
|---|---|
| `src/socmod/data.py` | Loads football-data seasons; keeps opening, closing, Bet365 and best prices |
| `src/socmod/core.py` | Dixon-Coles grid, de-vig, market inversion, rating fits (twin of `01_core.js`) |
| `src/socmod/sheets_model.py` | Walk-forward replica of the sheet's ratings and projections |
| `src/socmod/bets.py` | The sheet's `scoreBet_` and pick-logging rules, settlement, CLV, bootstrap |
| `src/socmod/features.py`, `ml.py` | ~110 pre-kickoff features; LightGBM move and outcome models |
| `src/socmod/evaluate.py` | Log loss, encompassing tests, move regressions |
| `src/socmod/v2.py`, `models/` | The compact line-move models that ship in the sheet |
| `apps_script/` | The Apps Script that runs in the Google Sheet |
| `scripts/` | Pipeline steps; `make_report.py` produces every number above |

Data: [football-data.co.uk](https://www.football-data.co.uk) (Joseph Buchdahl), via a public GitHub mirror.
