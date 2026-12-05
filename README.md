# FastAPI Model Serving

A production-style template for serving an ML model as a REST API.

- **FastAPI + Pydantic v2** request/response validation
- Model loaded **once at startup** via the lifespan hook
- /health, /predict and /predict/batch endpoints
- **Tests** with FastAPI's TestClient
- **Dockerfile** that trains and serves in one image

## Run locally
```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
# open http://localhost:8000/docs
```

## Example request
```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```
```json
{"label": "setosa", "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}}
```

## Docker
```bash
docker build -t model-api .
docker run -p 8000:8000 model-api
```

## Tests
```bash
pytest -q
```

Swap train.py and the Features schema to serve any scikit-learn, XGBoost or PyTorch model.
