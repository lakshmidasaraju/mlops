# Submission checklist

- [ ] `data/raw/V1.csv` has 800 rows and `data/raw/V2.csv` has 400 rows.
- [ ] Generation code and both raw datasets are included.
- [ ] Both versions have train/validation/test files with 60/20/20 split.
- [ ] `record_id` is excluded from model inputs.
- [ ] Feature store files are saved and shared feature function is used by train/API/batch.
- [ ] At least two feature combinations are compared.
- [ ] Three distinct models are compared, including Logistic Regression.
- [ ] At least one model is tuned.
- [ ] MLflow tracks versions, parameters and validation metrics; best model is registered.
- [ ] V1, V2 and pooled locked test metrics are reported for selected model and baseline.
- [ ] Prefect flow runs successfully.
- [ ] GitHub Actions runs valid and invalid request tests.
- [ ] FastAPI `/health` and `/predict` work.
- [ ] Two valid and one invalid API requests are demonstrated with curl/Postman/Thunder Client (not Swagger UI).
- [ ] `src/predict.py --input ... --output ...` works.
- [ ] Final fitted preprocessing/model pipeline is frozen in `models/`.
- [ ] PDF report generated from actual `reports/metrics.json`.
- [ ] GitHub repository link is submitted.

## Before final hand-in

The generated ZIP includes starter source code and generated raw data. You must run the training workflow on your own machine to create the final fitted model, MLflow evidence, metrics, API screenshots and final PDF report. Do not claim these artifacts exist until you have generated and checked them.
