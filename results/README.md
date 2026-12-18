# Results

There is one folder per experiment, named as in the paper (`exp01_` … `exp05_`).

&nbsp;All the files come from the executed run `notebooks/archive/GRU_BO_VaR_research_notebook_v6_executed.ipynb`, with values rounded to 4 decimals as they were printed. The `exp` notebooks have not been re-run on the real data (see the main README). If you do re-run them, they write full-precision files with the same names into these folders.

| Folder | Files |
| :---- | :---- |
| `exp01_data_stylized_facts/` | `stylized_facts_pre2020.csv`, `returns.png` |
| `exp02_garch_benchmarks/` | `tail_diagnostic.csv` (the benchmark backtests are in exp04's full table) |
| `exp03_bayesian_tuning/` | `search_summary.csv`, `budget_curve.csv`, `fanova_importance.csv`, `binding_fold_gru_tpe.csv`, `selected_configs.csv/.json`, `best_so_far_and_objectives.png`, `search_log_excerpt.txt` |
| `exp04_walkforward_backtests/` | `backtest_full_sample.csv` (all 12 models × 4 assets × 2 levels), `backtest_by_regime.txt`, `scorecard_per_asset.csv`, `scorecard_cross_asset.txt`, `seed_stability.txt`, `hypothesis_calibration_summary.csv`, `var_<asset>_<level>.png` |
| `exp05_hypothesis_tests/` | `dm_hypotheses_pooled.csv`, `dm_main_question_pooled.csv`, `dm_hypotheses_per_asset.csv`, `dm_gru_vs_others_per_asset.csv` |
| `cache/` | `selected_configs_v6_n100_w20_fast.json`; the Optuna DB and the `.pkl` forecasts when recomputed (git-ignored) |

&nbsp;

About the model names: GRU is the GRU tuned by TPE with the robust objective, i.e. the main model. GRU\_RS comes from random search and GRU\_meanobj from the TPE trials selected by the mean objective.&nbsp;

GRU\_ewma and GRU\_none are the same network with EWMA or no input scaling, for H4. COMB\_GJR\_t+GRU is the equal-weight average of GJR-t and the GRU, and HS250 is historical simulation on 250 days.