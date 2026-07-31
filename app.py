import os
import redis.exceptions
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import pandas as pd
from typing import Annotated
from fastapi import FastAPI
from src.pipeline.prediction.prediction_pipeline import PredictionPipeline
import redis
from prometheus_fastapi_instrumentator import Instrumentator
from src.constants.constants import final_model_path
import hashlib
import json
import asyncio
from typing import Optional


load_dotenv()

app = FastAPI()

REDIS_HOST = os.getenv("REDIS_HOST", "redis")


def _init_redis() -> Optional[redis.asyncio.Redis]:
    try:
        probe = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)
        probe.ping()
        probe.close()
        print("Redis connected")
        return redis.asyncio.Redis(host=REDIS_HOST, port=6379, decode_responses=True)
    except redis.exceptions.RedisError:
        print("Redis not available. Running without cache.")
        return None


r = _init_redis()


Instrumentator().instrument(app).expose(app)

predictor = PredictionPipeline(final_model_path)


class PredictRequest(BaseModel):
    text: Annotated[str, Field(min_length=250, max_length=5000)]

    def cache_key(self):
        raw = json.dumps(self.model_dump(), sort_keys=True)
        return f"Predict:{hashlib.sha256(raw.encode()).hexdigest()}"


@app.post("/predict")
async def predict(req: PredictRequest):

    key = req.cache_key()
    cached_result: Optional[str] = None

    if r is not None:
        try:
            cached_result = await r.get(key)
        except redis.exceptions.RedisError:
            cached_result = None
    if cached_result:
        print("Serving prediction from cache!")
        return json.loads(cached_result)
    df = pd.DataFrame(
        [
            {
                "text": req.text,
            }
        ]
    )
    proba = await asyncio.to_thread(predictor.predict, df)
    response = {"probability": float(proba[0][1])}
    if r:
        try:
            await r.set(key, json.dumps(response), ex=600)
        except redis.exceptions.RedisError:
            pass
    return response
