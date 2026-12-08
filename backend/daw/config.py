"""Paths and settings. Values can be overridden with environment variables or app/.env."""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = PACKAGE_DIR.parent
APP_DIR = BACKEND_DIR.parent
REPO_DIR = APP_DIR.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(APP_DIR / ".env")

PROJECTS_DIR = Path(os.environ.get("DAW_PROJECTS_DIR", APP_DIR / "projects"))
DATA_DIR = PACKAGE_DIR / "data"
PRIORS_PATH = DATA_DIR / "priors.json"
DATASETS_DIR = REPO_DIR / "datasets"

SR = 44100
PREVIEW_LUFS = -16.0          # loudness-matched A/B previews
EXPORT_LUFS = -14.0           # streaming reference
EXPORT_CEILING_DBTP = -1.0

GEMINI_MODEL = os.environ.get("DAW_GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_PLANNER_MODEL = os.environ.get("DAW_GEMINI_PLANNER_MODEL", GEMINI_MODEL)
AGENT_MAX_STEPS = int(os.environ.get("DAW_AGENT_MAX_STEPS", "8"))
LLM_TIMEOUT_S = float(os.environ.get("DAW_LLM_TIMEOUT_S", "45"))  # per model call; slower = fall back to rules


def gemini_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
