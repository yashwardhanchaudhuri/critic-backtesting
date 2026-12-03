from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT, artifact_path
from core.prompts import PromptCatalog, load_prompts, add_prompt_argument, check_cached_prompts

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI


BASELINES_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINES_ROOT.parent
DEFAULT_ENDPOINTS = BASELINES_ROOT / "configs" / "endpoints.json"


@dataclass(frozen=True)
class Endpoint:
    name: str
    base_url: str
    model: str
    api_key_env: str

    @classmethod
    def from_config(cls, name: str, value: dict[str, Any]) -> "Endpoint":
        missing = [key for key in ("base_url", "model", "api_key_env") if not value.get(key)]
        if missing:
            raise ValueError(f"Endpoint {name!r} is missing: {', '.join(missing)}")
        return cls(name=name, **{key: value[key] for key in ("base_url", "model", "api_key_env")})

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"Set {self.api_key_env} before calling endpoint {self.name!r}.")
        return key


@dataclass(frozen=True)
class Completion:
    text: str
    usage: dict[str, int]
    elapsed_seconds: float


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_paper_paths(paper: dict[str, Any]) -> dict[str, Any]:
    """Prepared manifest paths are relative to the artifact directory."""
    fields = {"paper_text", "paper_mmd", "reviewer2_json", "metadata_json", "prior_json", "baseline_matrix_path"}
    return {key: str(artifact_path(value).resolve()) if key in fields else value
            for key, value in paper.items()}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_endpoints(path: Path = DEFAULT_ENDPOINTS) -> dict[str, Endpoint]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Copy endpoints.example.json to endpoints.json and set the deployed URLs."
        )
    return {name: Endpoint.from_config(name, value) for name, value in read_json(path).items()}


def chat_completion(
    endpoint: Endpoint,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
) -> Completion:
    started = time.monotonic()
    client = OpenAI(base_url=endpoint.base_url.rstrip("/"), api_key=endpoint.api_key())
    response = client.chat.completions.create(
        model=endpoint.model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    usage = response.usage
    return Completion(
        text=response.choices[0].message.content or "",
        usage={
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        },
        elapsed_seconds=time.monotonic() - started,
    )


def endpoint_health(endpoint: Endpoint) -> dict[str, Any]:
    started = time.monotonic()
    client = OpenAI(base_url=endpoint.base_url.rstrip("/"), api_key=endpoint.api_key())
    try:
        models = client.models.list()
        visible_models = [model.id for model in models.data]
        status = "ok" if endpoint.model in visible_models else "model_not_listed"
        error = None
    except Exception as exc:  # Health probes must report all endpoint failures together.
        visible_models = []
        status = "unreachable"
        error = f"{type(exc).__name__}: {exc}"
    return {
        "endpoint": asdict(endpoint),
        "status": status,
        "visible_models": visible_models,
        "error": error,
        "elapsed_seconds": time.monotonic() - started,
    }


def load_prior(path: Path | None) -> str:
    if path is None:
        return ""
    value = read_json(path)
    for keys in (
        ("pass1_persona", "text"),
        ("persona", "text"),
        ("inspection_prior",),
        ("text",),
    ):
        current: Any = value
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                break
            current = current[key]
        else:
            if isinstance(current, str) and current.strip():
                return current.strip()
    raise ValueError(f"Could not find persona text in {path}.")


def prior_block(prior: str, prompts: PromptCatalog | None = None) -> str:
    if not prior:
        return ""
    prompts = prompts or load_prompts()
    return (
        prompts.render("baseline.prior", prior=prior.strip())
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_artifact(
    *,
    method: str,
    arm: str,
    paper_path: Path,
    review: Any,
    usage: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "method": method,
        "arm": arm,
        "paper_path": str(paper_path.resolve()),
        "paper_sha256": file_sha256(paper_path),
        "review": review,
        "usage": usage,
        "provenance": provenance,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
