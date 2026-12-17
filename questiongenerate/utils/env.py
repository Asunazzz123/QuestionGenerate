"""Load named endpoint profiles from a dotenv file and process overrides."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = (PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").is_file() else Path.cwd()) / ".env"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    base_url: str
    api_key: str = field(repr=False)
    model: str


def load_env(path: Path) -> dict:
    from dotenv import dotenv_values

    if not path.is_file() and path != DEFAULT_ENV_FILE:
        raise FileNotFoundError(f"dotenv file does not exist: {path}")
    settings = dotenv_values(path, interpolate=False) if path.is_file() else {}
    return {**settings, **os.environ}


def profile_name(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("provider names must start with a letter and use only letters, digits and _")
    return name.upper()


def load_profile(settings: dict, name: str) -> ModelProfile:
    name = profile_name(name)
    prefix = f"QG_{name}_"
    fields = ("BASE_URL", "API_KEY", "MODEL")
    values = {field: (settings.get(prefix + field) or "").strip() for field in fields}
    missing = [prefix + field for field, value in values.items() if not value]
    if missing:
        raise ValueError(f"missing provider settings: {', '.join(missing)}")
    if not values["API_KEY"].isascii() or re.search(r"\s", values["API_KEY"]):
        raise ValueError(f"{prefix}API_KEY must be an ASCII token without whitespace")

    try:
        url = urlsplit(values["BASE_URL"])
        valid = (url.scheme in {"http", "https"} and bool(url.hostname) and url.port != 0
                 and url.username is None and url.password is None
                 and not (url.query or url.fragment) and not re.search(r"\s", values["BASE_URL"]))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{prefix}BASE_URL must be an HTTP(S) API root without credentials, query or fragment")
    return ModelProfile(name, values["BASE_URL"].rstrip("/"), values["API_KEY"], values["MODEL"])
