**Nova Score**

Predictive credit/risk scoring pipeline with synthetic data generation and a training script. The project generates realistic user, trip, and transaction data, prepares features, and trains a model using classic ML and deep learning tooling.

**Features**
- Synthetic data generators for users, trips, and transactions (CSV/Parquet).
- Data merging utilities to create model-ready datasets.
- Training pipeline with PyTorch and scikit‑learn utilities.
- Node2Vec graph embeddings (optional) for relational signals.
- Reproducible environment and clear data/output structure.

**Repository Layout**
- `DatasetGenerator/`
  - `generate_user_data.py` — synthetic user profiles.
  - `generate_user_transactions.py` — synthetic transactions.
  - `generate_trip.py` — synthetic trips and telemetry.
  - `generate_driving_behaviour.py` — driver behavior time series.
  - `merge_trip_details.py` — merge/aggregate trip details.
  - `transaction_parquet_converter.py` — CSV → Parquet conversion.
- `DatasetCSV/` — generated CSV datasets (ignored by Git).
- `Sharded_Parquet/` — generated Parquet shards (ignored by Git).
- `Notebook/novascorePipeline.py` — end‑to‑end training pipeline.

**Key ML Frameworks and Tools**
- Core ML: `PyTorch (torch, torch.nn, DataLoader)`
- Classical ML utilities: `scikit‑learn (train_test_split, StandardScaler, roc_auc_score)`
- Data/arrays: `pandas`, `numpy`
- Embeddings/graphs: `node2vec`, `networkx`
- Orchestration/UX: `tqdm`
- Data synthesis: `Faker`, `random`, `uuid`, `pytz`
- File formats: CSV and Parquet (via pandas)
- Optional/Dev: `google.colab` helpers (only when running in Colab)

**Requirements**
Python 3.9+ is recommended.

Install dependencies:

```
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux
pip install --upgrade pip
pip install pandas numpy scikit-learn torch tqdm networkx node2vec Faker pytz
```

Tip: If you run into PyTorch install issues on Windows, follow the official PyTorch install selector for the right wheel (CPU or CUDA) and then install the rest.

**Data Generation**
All generators write into `DatasetCSV/` (CSV) or `Sharded_Parquet/` (Parquet). These folders are ignored by Git to keep the repo lightweight.

Examples (run from repo root):

```
python DatasetGenerator/generate_user_data.py
python DatasetGenerator/generate_user_transactions.py
python DatasetGenerator/generate_trip.py
python DatasetGenerator/generate_driving_behaviour.py

# Optional post‑processing
python DatasetGenerator/merge_trip_details.py
python DatasetGenerator/transaction_parquet_converter.py
```

Each script accepts standard CLI args (e.g., output paths, counts) where applicable. Run with `-h` for details:

```
python DatasetGenerator/generate_trip.py -h
```

**Training Pipeline**
Use the end‑to‑end training script to prepare features and train a model.

```
python Notebook/novascorePipeline.py
```

What it does (conceptually):
- Loads/merges the generated datasets.
- Splits train/validation sets (`train_test_split`).
- Scales numeric features (`StandardScaler`).
- Optionally builds graph embeddings with `node2vec` over relationships.
- Trains a PyTorch model and reports metrics (e.g., ROC‑AUC).

Note: `google.colab` imports are optional; if not running in Colab, those code paths are ignored or can be safely guarded.

**Git Hygiene and Large Files**
- CSV and Parquet outputs are excluded via `.gitignore`:
  - `*.csv`, `*.parquet`, `*.parq`
  - `DatasetCSV/`, `Sharded_Parquet/`
- If you accidentally committed data earlier, remove it from Git history using `git filter‑repo` or BFG, then force‑push. This keeps pushes small and prevents 1GB uploads.

**Common Tasks**
- Regenerate data after tweaking distributions: rerun the scripts in `DatasetGenerator/`.
- Convert heavy CSVs to Parquet for faster IO: run `transaction_parquet_converter.py`.
- Iterate on the model: edit `Notebook/novascorePipeline.py`, re‑run, compare metrics.

**Troubleshooting**
- Missing `torch`: install a compatible PyTorch version for your OS/CUDA.
- Node2Vec errors: ensure `networkx` and `node2vec` are installed; skip embeddings if not needed.
- Large pushes: verify `.gitignore` and remove previously committed data from history.

**License**
Add a license of your choice if this will be shared publicly.
