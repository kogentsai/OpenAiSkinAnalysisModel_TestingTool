"""Paths and settings. Values come from the .env file in the project root."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATASET_DIR = PROJECT_ROOT / "dataset"
BENCHMARK_IMAGES_DIR = DATASET_DIR / "original_images" / "dermatologist_marked"
LABELS_FILE = DATASET_DIR / "labels.csv"
SAMPLE_IMAGE = DATASET_DIR / "samples" / "face.jpg"
RESULTS_DIR = PROJECT_ROOT / "results"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "").strip()


def require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit(
            "OPENAI_API_KEY is not set.\n"
            "Copy .env.example to .env and put your key in it."
        )


def resolve_model(cli_value: str | None) -> str:
    model = (cli_value or DEFAULT_MODEL).strip()
    if not model:
        raise SystemExit("No model given. Set OPENAI_MODEL in .env or pass --model.")
    return model
