"""Load the four source-holdout prompts from YAML."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from string import Formatter
from types import MappingProxyType
from typing import Any, Mapping

import yaml

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parents[1] / "prompts/defaults.yaml"
# This is the interface between editable templates and the data supplied by code.
_TEMPLATE_FIELDS = {
    "source_holdout.inventory_system": (),
    "source_holdout.inventory_user": ("paper_id", "title", "sources"),
    "source_holdout.score_system": (),
    "source_holdout.score_user": ("concerns", "held_out_text"),
}


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys rather than silently choosing the last value."""


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str):
            raise ValueError("Prompt section names and keys must be strings")
        if key in result:
            raise ValueError(f"Duplicate prompt key: {key}")
        result[key] = loader.construct_object(value_node)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _read(path: Path) -> dict[str, str]:
    try:
        payload = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid prompt YAML in {path}: {error}") from error
    entries = payload.get("source_holdout") if isinstance(payload, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"Prompt file must contain a source_holdout mapping: {path}")
    values = {}
    for name, value in entries.items():
        key = f"source_holdout.{name}"
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Prompt {key} must be a nonempty string")
        _validate(key, value)
        values[key] = value
    return values


def _fields(template: str, key: str) -> set[str]:
    try:
        fields = set()
        for _, name, spec, conversion in Formatter().parse(template):
            if name is not None:
                if not name.isidentifier() or spec or conversion:
                    raise ValueError("Use simple {placeholder} names without formatting expressions")
                fields.add(name)
        return fields
    except ValueError as error:
        raise ValueError(f"Invalid template {key}: {error}") from error


def _validate(key: str, value: str) -> None:
    if key not in _TEMPLATE_FIELDS:
        raise ValueError(f"Unknown prompt: {key}")
    if "REPLACE_WITH_YOUR_PROMPT" in value:
        raise ValueError(f"Replace the example placeholder with your own prompt: {key}")
    expected = set(_TEMPLATE_FIELDS[key])
    actual = _fields(value, key)
    if actual != expected:
        raise ValueError(
            f"Prompt {key} placeholders differ: missing {sorted(expected - actual)}, "
            f"unknown {sorted(actual - expected)}"
        )


@lru_cache(maxsize=1)
def _defaults() -> Mapping[str, str]:
    if not DEFAULT_PROMPTS_PATH.exists():
        return MappingProxyType({})
    values = _read(DEFAULT_PROMPTS_PATH)
    missing = _TEMPLATE_FIELDS.keys() - values.keys()
    if missing:
        raise ValueError(f"Missing local default prompts: {sorted(missing)}")
    return MappingProxyType(values)


@dataclass(frozen=True)
class PromptCatalog:
    """An immutable prompt selection, safe to share among worker threads."""

    _values: Mapping[str, str]

    def text(self, key: str) -> str:
        return self._values[key]

    def render(self, key: str, **values: Any) -> str:
        return self.text(key).format(**values)

    def fingerprint(self, *sections: str) -> str:
        selected = {
            key: value for key, value in self._values.items()
            if not sections or key.split(".", 1)[0] in sections
        }
        payload = json.dumps(selected, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_prompts(path: str | Path | None = None) -> PromptCatalog:
    """Use local defaults or a complete supplied catalog, with optional overrides."""
    defaults = _defaults()
    selected = dict(defaults)
    if path is not None:
        selected.update(_read(Path(path).expanduser()))
    if not selected:
        raise FileNotFoundError(
            "No local prompt catalog. Supply --prompts /path/to/catalog.yaml, or create "
            "prompts/defaults.yaml from prompts/template.yaml.example and fill in the prompts."
        )
    missing = _TEMPLATE_FIELDS.keys() - selected.keys()
    if missing:
        raise ValueError(
            "No complete local default catalog is available; the supplied file must include "
            f"all four prompts. Missing: {sorted(missing)}"
        )
    return PromptCatalog(MappingProxyType(selected))


def add_prompt_argument(parser) -> None:
    parser.add_argument(
        "--prompts", type=Path,
        help="YAML prompt catalog or overrides; omitted entries use local prompts/defaults.yaml when available.",
    )
