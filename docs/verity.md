# Verity

An evidence-first analytics engine for financial AI. You, Claude or an autonomous agent propose trading ideas; Verity decides which ones survive.

## Does it work?

The engine was run on simulated markets where the right answer is known. In each, it tried 30 ideas and submitted its best one. "Naive" accepts that winner if its own Sharpe ratio is significant at 95%, which is common practice.

| Simulated market | Markets | Naive rule accepts | Verity accepts |
|---|---|---|---|
| Pure noise (every acceptance is false) | 100 | 56% | **0%** |
| Weak real edge (winner's average Sharpe 1.5) | 60 | 97% | 20% |
| Strong real edge (winner's average Sharpe 2.0) | 60 | 100% | 70% |

"Accepts" means a verdict of *supported* or *fragile*. Zero in 100 is consistent with a true false-acceptance rate of up to about 3%.

**The trade-off:** Verity misses most weak edges. With seven years of daily data they cannot be told apart from luck. More history and fewer, better-reasoned trials are what help.

These are simulations with zero trading costs, 30 assets and 1,764 days, and the planted edge is short-term reversal. Real markets are messier. Reproduce with `python -m verity calibrate --markets 100 --edge 0` (also `0.05` and `0.08`).

## Use it

```bash
pip install -r requirements.txt

python -m verity import --csv prices.csv                       # date,AAPL,MSFT,... or date,symbol,close[,volume...]
python -m verity import --yahoo SPY QQQ TLT GLD --start 2010-01-01   # needs: pip install yfinance
python -m verity evaluate  <dataset> "rank(-ts_sum(ret, 5))"
python -m verity gauntlet  <dataset> "rank(-ts_sum(ret, 5))"
python -m verity research  <dataset> --budget 40               # autonomous search, no API key
python -m verity risk      <dataset>
python -m verity allocate  <dataset>
```

**About Yahoo data.** The importer does not use Yahoo's dividend-adjusted prices. For shares quoted in cents or pence they can leave out about 99% of every dividend. It adjusts raw prices with Yahoo's dividend list instead, repairs short runs quoted 100x off, and drops holidays that Yahoo fills in. Each repair is listed in the audit. Re-import any Yahoo dataset made before this change; it gets a new id, and its trial count starts again at zero. A CSV with wrongly adjusted prices cannot be detected, so check its source.

**From Claude.** Run this in the repo folder, then ask Claude to research a dataset:

```bash
claude mcp add verity -- "$(pwd)/venv/bin/python" -m verity --home "$(pwd)/.verity" mcp
```

If Claude cannot find the `verity` module, add `-e PYTHONPATH="$(pwd)"` before `--`.

**With the Gemini agent** (needs `GOOGLE_API_KEY`):

```bash
python main.py "Is there a low-volatility premium here?" --mode quant --dataset <dataset>
```

**From Python.** Custom signals, including ML models, face the same tests:

```python
from verity import Engine, load_csv

engine = Engine()
ds = engine.add_dataset(load_csv("prices.csv"))["id"]
report = engine.run_gauntlet(ds, lambda p: -p.returns.rolling(5).sum(), label="reversal-v1")
print(report["verdict"])
```

Give each version of a Python signal a new label. The ledger cannot see inside your code.

## How it protects you

- **No peeking.** Alpha expressions can only look backward. Python signals are recomputed with the future deleted, and any change is a failure.
- **Every trial counts.** A permanent ledger, keyed to the data's contents, records every idea. More ideas mean a higher bar.
- **Sealed holdout.** The last 20% of history is hidden. It opens only for ideas that pass every critical development test, and each opening makes the next one harder to pass.
- **Realistic timing.** A signal at one close trades at the next close and earns from the one after. Positions drift, and costs and borrow fees are charged.

| Test | Passes when | Critical |
|---|---|---|
| Data integrity | No bad ticks, split errors, 100x unit errors or serious gaps, in the holdout too | Yes |
| No look-ahead | Signals do not change when the future is deleted | Yes |
| Profitable after costs | 95% bootstrap interval for Sharpe is above 0 | Yes |
| Beats the luck hurdle | Deflated Sharpe probability is at least 95% | Yes |
| Selection generalises | Probability of backtest overfitting is at most 20% | |
| Survives data snooping | Hansen SPA p-value is below 0.05 | |
| Survives friction | Still positive at double costs, and one bar late | |
| Not a lucky setting | Neighbouring windows keep at least half the Sharpe | |
| Consistent through time | Positive in at least 3 of 4 sub-periods | |
| Not just market exposure | Alpha t-statistic is above 2 | |
| Works on unseen data | Holdout confidence is at least 90%, stricter with each look | Yes |

Verdicts: **rejected** (a critical test failed), **fragile** (another test failed), **supported** (nothing failed; tests that could not run are named).

## Know the limits

- **Survivorship bias is on you.** If you test today's index members on past data, results are inflated and no test here can detect it. Use point-in-time membership.
- **The ledger only knows what you tell it.** Ideas tried elsewhere, or read in a paper that used the same history, are not counted. Changing the data, even by one ticker or one day, starts a new count.
- **The holdout is a convention, not a lock.** The raw data is on your disk.
- Daily or slower data only. No intraday data, options, futures rolls, taxes or dividends on unadjusted prices.
- Market impact and capacity figures use a generic square-root model, not your broker's fills.
- Supported does not mean profitable in future. Paper trade first. This is research software, not investment advice.

## Layout

`alpha.py` language, `backtest.py` simulator, `inference.py` statistics, `gauntlet.py` tests, `ledger.py` trial log, `risk.py` and `portfolio.py` analytics, `engine.py` facade, `tools.py` AI tools, with `api.py`, `mcp_server.py` and `__main__.py` as front doors. Run the tests with `pip install pytest httpx scikit-learn && python -m pytest tests`.
