"""
config.py
---------
Central configuration for the Car Damage Assessment application.
All values are read from environment variables (via .env file).
Replaces the hardcoded constants scattered across the original Jupyter notebooks.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if it exists (development convenience)
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Base configuration shared across all environments."""

    BASE_DIR: Path = Path(__file__).resolve().parent

    # ── Flask ────────────────────────────────────────────────────────────────
    SECRET_KEY: str = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")
    MAX_CONTENT_LENGTH: int = int(os.getenv("MAX_CONTENT_LENGTH_MB", "16")) * 1024 * 1024

    # ── Model Paths ──────────────────────────────────────────────────────────
    MODEL_PIPE2_PATH: Path = BASE_DIR / os.getenv(
        "MODEL_PIPE2_PATH", "data/models/pipe2_ft_model.h5"
    )
    MODEL_PIPE3_LOC_PATH: Path = BASE_DIR / os.getenv(
        "MODEL_PIPE3_LOC_PATH", "data/models/pipe3_loc_ft_model.h5"
    )
    MODEL_PIPE3_SEV_PATH: Path = BASE_DIR / os.getenv(
        "MODEL_PIPE3_SEV_PATH", "data/models/pipe3_sev_ft_model.h5"
    )
    CAT_LIST_PATH: Path = BASE_DIR / os.getenv(
        "CAT_LIST_PATH", "data/models/vgg16_cat_list.pkl"
    )

    # ── Upload ───────────────────────────────────────────────────────────────
    UPLOAD_FOLDER: Path = BASE_DIR / os.getenv("UPLOAD_FOLDER", "static/uploads")
    ALLOWED_EXTENSIONS: frozenset = frozenset({"jpg", "jpeg", "png", "webp"})

    # ── Image Processing ─────────────────────────────────────────────────────
    IMAGE_SIZE_224: tuple[int, int] = (224, 224)
    IMAGE_SIZE_256: tuple[int, int] = (256, 256)

    # ── Imagenet Class Index URL (for Pipe 1) ─────────────────────────────────
    IMAGENET_CLASS_INDEX_URL: str = (
        "https://storage.googleapis.com/download.tensorflow.org/"
        "data/imagenet_class_index.json"
    )

    # ── Logging ──────────────────────────────────────────────────────────────
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = os.getenv("LOG_FORMAT", "json")


class DevelopmentConfig(Config):
    DEBUG = True
    TESTING = False


class ProductionConfig(Config):
    DEBUG = False
    TESTING = False
    # In production, SECRET_KEY must be set via environment variable — never hardcoded.


class TestingConfig(Config):
    DEBUG = True
    TESTING = True
    # Point to lightweight test fixtures instead of real model files
    MODEL_PIPE2_PATH: Path = Config.BASE_DIR / "tests/fixtures/mock_model.h5"
    MODEL_PIPE3_LOC_PATH: Path = Config.BASE_DIR / "tests/fixtures/mock_model.h5"
    MODEL_PIPE3_SEV_PATH: Path = Config.BASE_DIR / "tests/fixtures/mock_model.h5"
    CAT_LIST_PATH: Path = Config.BASE_DIR / "tests/fixtures/mock_cat_list.pkl"


_config_map = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}


def get_config() -> type[Config]:
    env = os.getenv("FLASK_ENV", "development").lower()
    return _config_map.get(env, DevelopmentConfig)
