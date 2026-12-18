# GRU quantile networks tuned by Bayesian optimization for one-day Value-at-Risk

Can a small GRU, tuned by Bayesian optimization, beat GARCH for one-day VaR? That is the question of my final project for *Computational Neural Networks* (Alberic Gouzien).

The model is a GARCH-filtered GRU quantile network with 748 parameters. It forecasts the 99% and 95% one-day VaR of four asset classes: the S\&P 500, gold, long Treasuries and crude oil. I chose its hyper-parameters with Bayesian optimization (Optuna TPE) on four pre-2020 crisis folds, and compared that search, at equal budget, with random search and with an LSTM. Out of sample, over 2020–2025 (1,508 days), the GRU goes up against four GARCH-family models and historical simulation, using the Kupiec, Christoffersen, Dynamic Quantile and pooled Diebold–Mariano tests.

&nbsp;

## Main results

|  | GRU (TPE) | LSTM (TPE) | Best GARCH (GJR-FHS) | HS-250 |
| :---- | :---- | :---- | :---- | :---- |
| Valid backtests (Kupiec \+ Christoffersen, 8 asset × level cases) | 8/8 | 8/8 | 6/8 | 2/8 |
| Parameters | 748 | 8,608 | – | – |
| GRU pinball loss relative to the model, pooled over 4 assets (99% / 95%) | – | \+0.3% / \+0.2% (n.s.) | \+1.0% / \+0.9% (n.s.) | −20.9% / −9.8% (Holm p 0.30 / 0.08) |

In short, the recurrent models pass every backtest and no GARCH model does, but the GRU is not significantly more accurate than the good GARCH models.&nbsp;

## Experiments, in the same order as the paper

| ID | Paper section | Notebook | Data | Prompts | Results |
| :---- | :---- | :---- | :---- | :---- | :---- |
| exp01 | III-A Data acquisition & preprocessing; Table II | [`notebooks/exp01_data_stylized_facts.ipynb`](http://notebooks/exp01_data_stylized_facts.ipynb) | `data/raw/` (Yahoo Finance, via `src/data.py`) → `data/processed/` | how far back Yahoo Finance data goes, choosing 4 low-correlated assets and declining a 5th, the difference between raw and processed data&nbsp; | [`results/exp01_data_stylized_facts/`](http://results/exp01_data_stylized_facts/) |
| exp02 | II, III-B Baselines (GARCH-t, GJR-t, GJR-skew-t, GJR-FHS, HS-250); Table II tail diagnostic | [`notebooks/exp02_garch_benchmarks.ipynb`](http://notebooks/exp02_garch_benchmarks.ipynb) | `data/processed/` | hat could be trimmed from the project, which cut the GARCH models from 12 to 4, what EWMA scaling is, how the GJR-GARCH μ used to scale the GRU input is computed&nbsp; | [`results/exp02_garch_benchmarks/`](http://results/exp02_garch_benchmarks/) |
| exp03 | III-C/D GRU network & Bayesian optimization; IV-A, Table III, Fig. 2 | [`notebooks/exp03_bayesian_tuning.ipynb`](http://notebooks/exp03_bayesian_tuning.ipynb) | `^GSPC`, 2005–2019 only | what Bayesian optimization does and whether tuning on one asset is enough, the objective function J and why the GRU has 1,059 parameters, whether 15 trials are enough, moving to 100 trials, and how GRU-TPE differs from GRU-random, how the Tree-structured Parzen Estimator works and the test without input scaling.&nbsp; | [`results/exp03_bayesian_tuning/`](http://results/exp03_bayesian_tuning/) |
| exp04 | IV-B Walk-forward 2020–2025 & VaR backtests; Table IV, Fig. 3 | [`notebooks/exp04_walkforward_backtests.ipynb`](http://notebooks/exp04_walkforward_backtests.ipynb) | all 4 assets | explain the test that are run to check validity, what the walk-forward design is, what passing at 5% means, whether the other three assets use pre-2020 data and the yearly retraining on all previous years&nbsp;&nbsp; | [`results/exp04_walkforward_backtests/`](http://results/exp04_walkforward_backtests/) |
| exp05 | IV-C Diebold–Mariano tests of H1–H4 and of the research question; Table V | [`notebooks/exp05_hypothesis_tests.ipynb`](http://notebooks/exp05_hypothesis_tests.ipynb) | forecasts from exp04 | the analysis of the first run and fixing the notebook seeds, the findings, the sentence about pooling assets and the Holm correction&nbsp; | [`results/exp05_hypothesis_tests/`](http://results/exp05_hypothesis_tests/) |

One thing to know about where the numbers come from. Every number in the paper and every file in results/ comes from a single executed run, [notebooks/archive/GRU\_BO\_VaR\_research\_notebook\_v6\_executed.ipynb](http://notebooks/archive/GRU_BO_VaR_research_notebook_v6_executed.ipynb), done on Google Colab with a T4 GPU in December 2026\. Its outputs are kept in the notebook, and I exported the CSV files in results/expXX\_\*/ from what it printed.

The five notebooks `exp01`–`exp05` and the `src/` package are a modular refactor of that same notebook: same code, same settings, just split so that each section of the paper has its own notebook. I have not re-run them on the real data. They were only smoke-tested end to end on synthetic returns (`VAR_QUICK=1`), which is why they carry no outputs. For the actual run, read the archived v6 notebook.

## Reproducing the results

Recomputing everything from scratch takes about 5–6 h on a Colab T4, between the 300 Optuna trials and the walk-forwards. There are two cheaper ways.

The quickest is to just read the run: open the archived v6 notebook, all the outputs are saved in it and nothing needs to be computed.

The other is to re-run from the original cache, which takes minutes. The v6 run saved its intermediate files on Google Drive (`MyDrive/VaR_GRU_BO/`). Copy `data/*.csv` into `data/raw/`, and everything in `results/` (the Optuna database `optuna_v6_fast.db`, `reeval_v6_*.csv`, `selected_configs_v6_*.json`, and the GARCH and walk-forward `.pkl` files) into `results/cache/`. `src/` uses the same file names as the v6 notebook, so the `exp` notebooks will then only read finished searches and forecasts instead of training anything.

```sh
pip install -r requirements.txt
cd notebooks
VAR_QUICK=1 jupyter nbconvert --to notebook --execute exp0*.ipynb   # smoke test, minutes (needs data/raw/, not for results)
jupyter nbconvert --to notebook --execute exp0*.ipynb               # full run, or fast with the cache above
```

The key settings live in `src/config.py`. The test sample starts on 2020-01-01, GARCH is refitted every 10 days, each search has 100 trials of which 20 are random warm-up, the regime-robust objective uses λ \= 0.5, the walk-forward retrains every year with 2 seeds, and the VaR levels are 1% and 5%.

&nbsp;