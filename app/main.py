from datetime import datetime
import logging
import os


from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
import pandas as pd



from app.api import dataset_routes
from app.api import model_routes
from app.api import predict_routes

from app.core.config import DATASET_PATH
from app.core.exceptions import register_exception_handlers
from app.core.lifespan import lifespan

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("churn-service")

app = FastAPI(
    title="Churn Prediction Service",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Раздача статики (фронтенд)
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def root():
    return FileResponse(os.path.join(static_dir, "index.html"))

register_exception_handlers(app)

# Подключаем роутеры из папки api
app.include_router(dataset_routes.router)
app.include_router(model_routes.router)
app.include_router(predict_routes.router)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "model") and app.state.model is not None,
        "dataset_present": os.path.exists(DATASET_PATH),
        "uptime": "up"
    }