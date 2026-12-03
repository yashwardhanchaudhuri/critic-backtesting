"""Synthetic catalogs for tests; no private prompt files are required."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
from unittest.mock import patch

import yaml

from core import prompts


def synthetic_catalog():
    catalog = {}
    for key, fields in prompts._TEMPLATE_FIELDS.items():
        section, name = key.split(".")
        catalog.setdefault(section, {})[name] = (
            f"Synthetic instruction for {key}.\n"
            + "\n".join("{" + field + "}" for field in fields)
        )
    return catalog


@contextmanager
def synthetic_prompt_defaults():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "defaults.yaml"
        path.write_text(yaml.safe_dump(synthetic_catalog()), encoding="utf-8")
        with patch.object(prompts, "DEFAULT_PROMPTS_PATH", path):
            prompts._defaults.cache_clear()
            try:
                yield
            finally:
                prompts._defaults.cache_clear()
