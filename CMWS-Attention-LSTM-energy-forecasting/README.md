# CMWS-Attention-LSTM: monthly industrial electricity forecasting

Code for the manuscript *"Causal Multi-Window Smoothing and Attention-Enhanced LSTM for Monthly Industrial Electricity Forecasting: A Rolling-Origin Evaluation and Ablation Study"* (submitted to *Energies*).

The industrial electricity records are **confidential and not included**. Aggregate results are in `results/`.

## What the code does

| Part | Output | Manuscript |
|---|---|---|
| Rolling-origin experiment: 21 one-month-ahead origins (Jan 2024–Sep 2025), 4 recurrent models × 10 seeds, 8 baselines | `rolling_seed_metrics.csv`, `rolling_summary.csv` | Tables 4–5 |
| Paired comparisons: DM-type test (HAC bandwidth 2), Holm adjustment, circular block bootstrap | `statistics/statistical_comparisons.csv` | Table 6 |
| Three-step recursive forecasts, Oct–Dec 2025 | `terminal_seed_metrics.csv`, `terminal_summary.csv` | Table 7 |
| Check against the reported values | `manuscript_comparison.csv` | — |

## Run

```bash
pip install -r requirements.txt
python cmws_attention_lstm.py data1_clean.csv --out results_rerun
```

In Google Colab, run `cmws_attention_lstm.py` in a cell and upload the CSV when asked. Results download as a zip file. A full run takes about 15 minutes on a CPU.

**Input:** 48 consecutive monthly records, January 2022 to December 2025, with columns `Date, EnergyUsage, EnergyCost`. The raw utility export (`Billing Month, Energy Usage (kWh), Energy Cost ($)`, months written like `22-Jan`) is also accepted.

`--extended` adds optional exploratory benchmarks (moving averages, SSA variants, GRU, ARIMA). They are not reported in the paper.

## Reproducibility

A rerun with Python 3.13, NumPy 2.5, PyTorch 2.15, scikit-learn 1.9 and statsmodels 0.15 (see `results/environment.json`) reproduced every reported result for the four recurrent models, the paired comparisons and the recursive forecasts. Only the Holt baseline, whose optimizer depends on the statsmodels version, differed slightly (MAE 8,587 vs 8,525 kWh); this changes no comparison.

The files in `results/` come from that rerun. Per-month forecasts, residuals and losses are not included, because they would reveal the confidential monthly values.

## License

MIT — see `LICENSE`.
