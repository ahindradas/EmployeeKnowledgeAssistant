import json
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT / "config" / ".env")


def load_config():
    with (PROJECT_ROOT / "config" / "config.json").open(encoding="utf-8") as file:
        return json.load(file)


def get_api_key(provider="openai"):
    variable = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}.get(provider.lower())
    if not variable:
        raise ValueError(f"Unsupported provider: {provider}")
    return os.getenv(variable, "").strip()


def provider_ready(provider):
    return bool(get_api_key(provider))
