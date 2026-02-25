# DRW Crypto – Full pipeline (Google Colab)

Single notebook that runs the full DRW Crypto Market Prediction pipeline in **Google Colab**, with the **raw** data folder in your Google Drive. No local setup required.

---

## Goal

**Predict a continuous market label** from order-book and flow features (bid/ask, buy/sell, volume, and hundreds of precomputed features) for the [DRW Crypto Market Prediction](https://www.kaggle.com/competitions/drw-crypto-market-prediction) competition. The pipeline trains and compares multiple models (linear, tree, and neural), evaluates them with time-based backtesting to avoid lookahead bias, explains predictions with SHAP, and produces a submission file ready for the leaderboard.

---

## Prerequisites

1. **Data:** Download the competition data from [Kaggle](https://www.kaggle.com/competitions/drw-crypto-market-prediction/data) (`train.parquet`, `test.parquet`, `sample_submission.csv`).
2. **Google Drive:** Create a folder (e.g. `DRW Crypto`) and inside it a **`raw`** folder. Put the three files in `raw/`.
3. **Colab:** Upload the notebook to Colab (File → Upload notebook) or open it from Drive.

---

## Pipeline sections

| Section | Contents |
|--------|----------|
| **1. Install & mount** | `pip` install (pandas, pyarrow, sklearn, xgboost, lightgbm, shap, torch, etc.); mount Google Drive. |
| **2. Load data** | Set `RAW_DIR` to your Drive path (e.g. `/content/drive/MyDrive/DRW Crypto/raw`); load train/test/sample_submission. |
| **3. EDA** | Head, describe, label distribution, volume/buy/sell plots, missing values, label over row index, correlation heatmap, label vs features, order-book metrics, volume quartiles, X-column correlation with label. |
| **4. Feature engineering** | Inlined leak-free features: instant (bid/ask, buy/sell, volume), rolling (5/15/60), lags (1/5/15), optional time, and all X_1..X_780 columns. |
| **5. Backtest & training** | **Baselines:** Ridge, Random Forest, XGBoost, LightGBM. **Neural:** MLP (tabular), Transformer (sequence, SEQ_LEN=60), optional GNN (sequence, if torch-geometric installed). Time-based expanding-window splits (3 folds, 20% val). |
| **6. SHAP analysis** | LinearExplainer (Ridge), TreeExplainer (RF/XGB/LGB), DeepExplainer (MLP); summary plots and mean \|SHAP\| bar chart for MLP. |
| **7. Results & submission** | Best model by RMSE; fit on full train, predict on test (with test sequences if best is Transformer/GNN); save submission to Drive and download. |

---

## Backtest results (example run)

Time-based backtest (3 folds, 20% validation). Rows are in time order; no timestamp column.

| model          | rmse_mean | rmse_std | mae_mean |
|----------------|-----------|----------|----------|
| ridge          | 2.0595    | 0.9026   | 1.5934   |
| random_forest  | 1.3602    | 0.3012   | 0.8524   |
| xgboost        | 1.2337    | 0.1042   | 0.8383   |
| lightgbm       | **1.1395**| 0.1163   | 0.7675   |
| mlp            | 1.1454    | **0.0740** | **0.7505** |
| transformer    | 1.3298    | 0.1341   | 0.8274   |

- **Best RMSE:** LightGBM (1.14).
- **Best MAE & most stable:** MLP (0.75 MAE, 0.07 rmse_std).
- **GNN:** Optional; add `!pip install torch-geometric` before the neural-models cell if you want it (often skipped on Colab).

---

## How to run

1. Open [`colab_full_pipeline.ipynb`](colab_full_pipeline.ipynb) in Google Colab.
2. In the **path cell**, set:
   ```python
   RAW_DIR = "/content/drive/MyDrive/DRW Crypto/raw"  # or your path
   ```
3. Run all cells (Runtime → Run all). The first cell will mount Drive (approve access when prompted).
4. Submission is written to Drive and downloaded as `submission.csv`.

---

## Files produced

- **Summary table** in the notebook (all models’ RMSE/MAE).
- **SHAP** summary plots and MLP mean \|SHAP\| bar chart (in notebook).
- **Submission:** `submission.csv` saved to your Drive folder and downloaded.

---

## Competition

[DRW Crypto Market Prediction](https://www.kaggle.com/competitions/drw-crypto-market-prediction) on Kaggle. Data: `train.parquet`, `test.parquet`, `sample_submission.csv` in a **raw** folder (local or on Drive for this Colab pipeline).
