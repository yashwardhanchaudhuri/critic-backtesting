"""Check external source-holdout catalogs and the evaluator's model boundary."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

from core import prompts as prompt_module
from core.prompts import load_prompts
from Method.backtesting import symmetric_source_holdout as holdout
from prompt_helpers import synthetic_catalog, synthetic_prompt_defaults


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(synthetic_prompt_defaults())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def catalog(self, overrides):
        path = self.root / "custom.yaml"
        path.write_text(yaml.safe_dump(overrides), encoding="utf-8")
        return load_prompts(path)

    def test_overrides_preserve_unmodified_prompts(self):
        defaults = load_prompts()
        custom = self.catalog({"source_holdout": {"inventory_system": "Custom inventory"}})
        self.assertEqual(custom.text("source_holdout.inventory_system"), "Custom inventory")
        self.assertEqual(custom.text("source_holdout.score_user"), defaults.text("source_holdout.score_user"))
        self.assertEqual(load_prompts().fingerprint(), defaults.fingerprint())
        self.assertNotEqual(custom.fingerprint(), defaults.fingerprint())

    def test_four_prompts_work_without_local_defaults(self):
        with patch.object(prompt_module, "DEFAULT_PROMPTS_PATH", self.root / "absent.yaml"):
            prompt_module._defaults.cache_clear()
            self.addCleanup(prompt_module._defaults.cache_clear)
            with self.assertRaisesRegex(FileNotFoundError, "No local prompt catalog"):
                load_prompts()
            catalog = synthetic_catalog()
            self.assertEqual(len(catalog["source_holdout"]), 4)
            selected = self.catalog(catalog)
            self.assertIn("Synthetic", selected.render("source_holdout.inventory_system"))
            catalog["legacy"] = {"unrelated_system": "Legacy catalog entry"}
            self.assertEqual(self.catalog(catalog).fingerprint(), selected.fingerprint())
            with self.assertRaisesRegex(ValueError, "all four prompts"):
                self.catalog({"source_holdout": {"inventory_system": "Only one prompt"}})

    def test_invalid_yaml_and_placeholders_are_rejected(self):
        path = self.root / "invalid.yaml"
        for content in (
            "",
            "[]",
            "source_holdout: {}",
            "source_holdout: {inventory_system: null}",
            "source_holodut: {inventory_system: Typo}",
            "source_holdout: {inventory_systm: Typo}",
            "source_holdout: {inventory_user: '{sources}'}",
            "source_holdout: {score_user: '{concerns.__class__} {held_out_text}'}",
            "source_holdout: {inventory_system: first, inventory_system: second}",
            "source_holdout: [broken",
            "!!python/object:builtins.object {}",
        ):
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_prompts(path)

    def test_custom_holdout_templates_preserve_source_exclusion(self):
        custom = self.catalog({"source_holdout": {
            "inventory_system": "CUSTOM_INVENTORY", "inventory_user": "{paper_id}: {title}\n{sources}",
            "score_system": "CUSTOM_SCORE", "score_user": "{concerns}\n{held_out_text}",
        }})
        judge = Mock()
        judge.complete.side_effect = [json.dumps({"concerns": [{"id": "C001"}]}), json.dumps({"rows": [{"id": "C001", "label": "CAUGHT"}]})]
        inventory = holdout.build_inventory(judge, "p1", "Title", "A", {"A": "SECRET_CANDIDATE", "B": "Contributor"}, custom)
        holdout.score_holdout(judge, inventory, "SECRET_CANDIDATE", custom)
        first, second = judge.complete.call_args_list
        self.assertEqual(first.args[0], "CUSTOM_INVENTORY")
        self.assertNotIn("SECRET_CANDIDATE", first.args[1])
        self.assertIn("Contributor", first.args[1])
        self.assertEqual(second.args[0], "CUSTOM_SCORE")
        self.assertIn("SECRET_CANDIDATE", second.args[1])

    def test_changed_yaml_invalidates_resumed_holdout_before_provider_calls(self):
        (self.root / "a.txt").write_text("Concern A")
        (self.root / "b.txt").write_text("Concern B")
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"papers": [{"paper_id": "p1", "sources": {"A": "a.txt", "B": "b.txt"}}]}))
        config = self.root / "config.yaml"
        config.write_text("{}")
        overrides = self.root / "custom.yaml"
        overrides.write_text("source_holdout:\n  inventory_system: First instruction\n")
        argv = ["runner", "--manifest", str(manifest), "--config", str(config), "--output-dir", str(self.root / "run"), "--prompts", str(overrides), "--bootstrap-draws", "10"]
        judge = Mock()
        judge.complete.side_effect = lambda system, user, **kw: json.dumps(
            {"concerns": [{"id": "C001"}]} if kw["call_label"] == "holdout_inventory"
            else {"rows": [{"id": "C001", "label": "CAUGHT"}]}
        )
        with patch.object(sys, "argv", argv), patch.object(holdout, "provider_from_config", return_value=judge) as factory, redirect_stdout(io.StringIO()):
            holdout.main()
            factory.reset_mock()
            overrides.write_text("source_holdout:\n  inventory_system: Changed instruction\n")
            with self.assertRaisesRegex(ValueError, "Cached inputs changed"):
                holdout.main()
            factory.assert_not_called()

    def test_validate_only_needs_no_prompts_or_judge_configuration(self):
        for filename in ("a.txt", "b.txt"):
            (self.root / filename).write_text("Example critique", encoding="utf-8")
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({
            "papers": [{"paper_id": "p1", "sources": {"A": "a.txt", "B": "b.txt"}}],
        }), encoding="utf-8")
        argv = ["runner", "--manifest", str(manifest), "--validate-only"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(holdout, "load_prompts") as load_catalog,
            patch.object(holdout, "provider_from_config") as provider,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            holdout.main()
        self.assertIn("Validated 1 papers and 2 paired sources", stdout.getvalue())
        load_catalog.assert_not_called()
        provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
