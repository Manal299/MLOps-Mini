# careem-mlops-skeleton

Minimal end-to-end **train → save → serve** example for interviews.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                                     # trains & saves ./models/model.joblib
uvicorn serve:app --host 0.0.0.0 --port 8000        # start API

# test
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" \
  -d @sample-request.json
```

## API

* `GET /health` → `{"status":"ok"}`
* `POST /predict` → body: `{"features":[float,...]}` → `{ "proba": 0.12, "label": 0 }`

## Notes

* Selects best model by **PR-AUC**; also reports **F1**.
* Reproducible runs via `random_state=42`, pinned deps.