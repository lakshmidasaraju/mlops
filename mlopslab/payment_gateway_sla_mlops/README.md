# Set 11 — Predicting Service-Level Breaches in a Digital Payment Gateway

An end-to-end MLOps reference implementation for a five-minute SLA-breach classification task.

## 1. What is included

- Deterministic synthetic data generator for V1 (800 rows, seed 42) and V2 (400 rows, seed 43).
- Exact input column names and physical ranges from the examination brief.
- Per-version 60/20/20 stratified splits with `random_state=21`.
- Reusable feature transformation function shared by training, batch prediction and API inference.
- Two feature combinations and three distinct algorithms: Logistic Regression, tuned Random Forest and HistGradientBoosting.
- Macro F1 primary validation selection; precision, recall, accuracy and confusion matrices also recorded.
- Locked test evaluation for V1, V2 and pooled records, plus Logistic Regression baseline.
- MLflow experiment tracking and registered selected model.
- Prefect orchestration.
- FastAPI `/health` and `/predict`.
- Valid and invalid API tests.
- GitHub Actions CI.
- Batch CLI `src/predict.py`.
- Report generator that builds a PDF from actual run metrics.

## 2. Environment setup

Python 3.10 or 3.11 is recommended.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

## 3. Run the full workflow

From the repository root:

```bash
python pipeline.py
```

Or run stages separately:

```bash
python -m src.generate_data
python -m src.splitting
python -m src.train
```

Expected generated artifacts:

- `data/raw/V1.csv`, `data/raw/V2.csv`
- `data/processed/V1/{train,validation,test}.csv`
- `data/processed/V2/{train,validation,test}.csv`
- `data/feature_store/*_features.csv`
- `models/best_model.joblib`
- `models/model_metadata.json`
- `reports/metrics.json`
- local MLflow tracking data under `mlruns/`

The training script uses only training data to fit imputers/scalers/models. Validation data selects the best model and feature set. Locked test data is evaluated only after selection.

## 4. MLflow

After training:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. The selected pipeline is registered as `PaymentSLAClassifier`. The local file-based MLflow store is suitable for a single-user examination demonstration; production registries normally use a database-backed tracking server.

## 5. FastAPI

Run after training:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Health request

```bash
curl http://127.0.0.1:8000/health
```

### Valid prediction 1

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"requests_per_second\":500,\"cpu_utilization\":45,\"pending_requests\":100,\"upstream_latency\":150,\"retry_rate\":5,\"active_instances\":10,\"cache_hit_rate\":80,\"promotion_active\":0}"
```

### Valid prediction 2

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"requests_per_second\":1800,\"cpu_utilization\":95,\"pending_requests\":1400,\"upstream_latency\":850,\"retry_rate\":30,\"active_instances\":3,\"cache_hit_rate\":20,\"promotion_active\":1}"
```

### Invalid request (negative request rate; expected HTTP 422)

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"requests_per_second\":-1,\"cpu_utilization\":45,\"pending_requests\":100,\"upstream_latency\":150,\"retry_rate\":5,\"active_instances\":10,\"cache_hit_rate\":80,\"promotion_active\":0}"
```

CPU outside 10–100% is also rejected with HTTP 422.

## 6. Tests

The tests require the model artifact, so train first:

```bash
pytest -v
```

The suite covers health, two valid prediction requests, negative request rate, CPU above 100%, and CPU below 10%.

## 7. Batch prediction

Input CSV must include `record_id` and all eight raw input columns. The target column is not required and is ignored by the feature selection.

```bash
python -m src.predict --input data/raw/V1.csv --output reports/V1_predictions.csv
```

Output columns: `record_id`, `prediction` (0 or 1).

## 8. Generate PDF report

After training:

```bash
python make_report.py
```

This reads `reports/metrics.json` and creates `reports/Payment_Gateway_SLA_MLOps_Report.pdf` using actual experiment and test metrics. Do not submit invented metric values.

## 9. GitHub submission

```bash
git init
git add .
git commit -m "Complete Set 11 Payment SLA MLOps"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/payment-gateway-sla-mlops.git
git push -u origin main
```

Replace `YOUR_USERNAME`. Do not commit `.venv/`, caches, or unnecessary local environment files.

## 10. Important examination notes

- `record_id` is only an identifier and is never selected as a model feature.
- The simulation equation, latent noise and target are never model inputs.
- The risk formula is used only to create labels.
- The preprocessing pipeline is fitted inside each training pipeline and then serialized with the model.
- Model selection uses pooled validation macro F1 only.
- The test split is locked until final evaluation.
- V1/V2 are split separately, so each retains its own 60/20/20 partition.
- Feature engineering is deterministic and shared by training and inference.
- Synthetic data provides a controlled demonstration; it is not evidence of real payment-gateway production performance.
