# Titanic Survival Prediction

Simple project demonstrating training and serving a Titanic survival prediction model.

Contents
- `Coding/train_titanic_model.py` — training script that builds and saves a scikit-learn Pipeline to `titanic_model.pkl`.
- `Coding/fast_api.py` — FastAPI app exposing a `/predict` endpoint.
- `Coding/streamlit.py` — Streamlit frontend that calls the FastAPI backend.
- `data/titanic1.csv` — Titanic dataset used for training.
- `titanic_model.pkl` — trained pipeline (saved by the training script).

Requirements

Install dependencies from `requirements.txt` (created/managed by you):

```bash
pip install -r requirements.txt
```

Typical packages used in this project:
- fastapi
- uvicorn
- scikit-learn
- pandas
- joblib
- streamlit
- requests

Train the model

Run the training script to generate `titanic_model.pkl` (if not already present):

```bash
python Coding/train_titanic_model.py
```

This will read `data/titanic1.csv`, train a Pipeline (preprocessing + classifier), evaluate on a test split, and save `titanic_model.pkl` in the repository root.

Run the FastAPI backend

Start the API (from repository root):

```bash
uvicorn Coding.fast_api:app --reload --host 0.0.0.0 --port 8000
```

The app exposes:
- `GET /` — health message
- `POST /predict` — prediction endpoint (expects JSON payload described below)

Example `POST /predict` payload

```json
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22.0,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Embarked": "S"
}
```

Example curl call

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d @payload.json
```

Response

The backend returns a JSON object containing at least the prediction and a probability-like value. Recent code returns `survival_probability`:

```json
{
  "prediction": 0,
  "result": "Did Not Survive",
  "survival_probability": 0.0
}
```

Run the Streamlit frontend

From the repository root run:

```bash
streamlit run Coding/streamlit.py
```

The Streamlit app will call the FastAPI backend at `http://127.0.0.1:8000/predict` by default — ensure the API is running first.

Troubleshooting

- Key/Field errors: The frontend expects either `survival_probability` or `probability` in the API response. If you get a `KeyError`, ensure the backend returns one of these keys.
- Model file missing: `fast_api.py` looks for `titanic_model.pkl` in a few common locations. If the model is not found, run the training script to create it.
- Port conflicts: change the `--port` value passed to `uvicorn` or update the URL in `streamlit.py` accordingly.

Next steps / Improvements

- Add unit tests for the API and frontend parsing.
- Add Dockerfile + docker-compose for one-command local setup.
- Harden input validation and add OpenAPI examples.

Files changed
- Created: [README.md](README.md)

If you want, I can also:
- Add a `requirements.txt` or `environment.yml` with exact versions.
- Create a Dockerfile and a `docker-compose.yml` for local deployment.
