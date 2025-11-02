# Predictive Maintenance for Automotive (IoT + GCP + ML)

End-to-end template using NASA CMAPSS (Kaggle) or synthetic data to learn Remaining Useful Life (RUL). Includes BigQuery schema & SQL.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_kaggle_cmapss.py   # optional: requires Kaggle CLI
python train.py --data_dir ./data
```
