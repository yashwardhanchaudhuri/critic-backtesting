"""Read the judge settings used by source-holdout evaluation."""

from dataclasses import dataclass
import os
from pathlib import Path

import yaml


@dataclass(frozen=True)
class LLMModelConfig:
    provider: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 32000


@dataclass(frozen=True)
class AnalysisConfig:
    llm: LLMModelConfig


@dataclass(frozen=True)
class AppConfig:
    analysis: AnalysisConfig
    api_keys: dict[str, str]

    def get_api_key(self, provider: str) -> str:
        return os.environ.get(f"{provider.upper()}_API_KEY", self.api_keys.get(provider, ""))


def load_config(config_path: str | Path) -> AppConfig:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    analysis = raw.get("analysis", {}) if isinstance(raw, dict) else {}
    llm = analysis.get("llm", {}) if isinstance(analysis, dict) else {}
    if not isinstance(llm, dict):
        raise ValueError("analysis.llm must be a mapping")
    model = llm.get("model")
    if not isinstance(model, str) or not model.strip() or model.strip() == "YOUR_JUDGE_MODEL":
        raise ValueError("Set analysis.llm.model in the judge configuration")
    return AppConfig(
        analysis=AnalysisConfig(LLMModelConfig(
            provider=llm.get("provider", "gemini").strip().lower(),
            model=model.strip(),
            temperature=float(llm.get("temperature", 0.0)),
            max_tokens=int(llm.get("max_tokens", 32000)),
        )),
        api_keys=raw.get("api_keys") or {},
    )
