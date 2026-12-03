"""Exercise optional prompt files at the model boundary without network calls."""

from contextlib import redirect_stdout
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Method/AGIP"))
sys.path.insert(0, str(ROOT / "Baselines/adapters"))

from core.prompts import check_cached_prompts, load_prompts
from core import prompts as prompt_module
from prompt_helpers import synthetic_catalog, synthetic_prompt_defaults
from Method.AGIP import enhanced_two_pass, issue_matrix_pipeline, persona_ablation, vanilla_flaw_finder
from Method.backtesting import symmetric_source_holdout as holdout
from Baselines.generate_pilot import command_for
from Baselines import evaluate_cross_method as pooled
from Baselines.adapters import deepreview_adapter, reviewer2


class FakeModel:
    instances = []

    def __init__(self, **kwargs):
        self.calls = []
        self.usage_records = []
        self.usage_summary = {"total_tokens": 2}
        self.instances.append(self)

    def complete(self, system, user, **kwargs):
        self.calls.append((system, user))
        self.usage_records.append({"total_tokens": 1})
        return "GENERATED_PERSONA" if len(self.calls) == 1 else "Generated critique"


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(synthetic_prompt_defaults())
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        FakeModel.instances = []

    def catalog(self, overrides):
        path = self.root / "custom.yaml"
        path.write_text(yaml.safe_dump(overrides), encoding="utf-8")
        return load_prompts(path)

    def test_omitting_file_preserves_defaults_after_overrides(self):
        defaults = load_prompts()
        custom = self.catalog({"agip": {"pass1_system": "Custom planning instruction"}})
        self.assertEqual(custom.text("agip.pass1_system"), "Custom planning instruction")
        self.assertEqual(custom.text("agip.pass2_user"), defaults.text("agip.pass2_user"))
        self.assertEqual(load_prompts().fingerprint(), defaults.fingerprint())
        self.assertNotEqual(custom.fingerprint("agip"), defaults.fingerprint("agip"))
        self.assertEqual(custom.fingerprint("issue_judge"), defaults.fingerprint("issue_judge"))

    def test_complete_supplied_catalog_works_without_local_defaults(self):
        path = self.root / "complete.yaml"
        path.write_text(yaml.safe_dump(synthetic_catalog()))
        with patch.object(prompt_module, "DEFAULT_PROMPTS_PATH", self.root / "absent.yaml"):
            prompt_module._defaults.cache_clear()
            try:
                with self.assertRaisesRegex(FileNotFoundError, "No local prompt catalog"):
                    load_prompts()
                selected = load_prompts(path)
                self.assertIn("Synthetic", selected.render("agip.pass1_system"))
                path.write_text("agip:\n  pass1_system: Only one prompt\n")
                with self.assertRaisesRegex(ValueError, "must include all prompts"):
                    load_prompts(path)
            finally:
                prompt_module._defaults.cache_clear()

    def test_catalogs_are_isolated_across_workers(self):
        first = self.catalog({"agip": {"pass1_system": "First run"}})
        second = self.catalog({"agip": {"pass1_system": "Second run"}})
        with ThreadPoolExecutor(max_workers=2) as pool:
            actual = list(pool.map(lambda value: value.text("agip.pass1_system"), [first, second]))
        self.assertEqual(actual, ["First run", "Second run"])
        with self.assertRaises(TypeError):
            first._values["agip.pass1_system"] = "Changed"

    def test_bad_files_fail_before_a_model_can_be_created(self):
        cases = [
            "", "[]", "agip: {}", "agip: text", "agip: {pass1_system: null}",
            "agip: {pass1_system: false}", "agip: {pass1_system: '   '}",
            "agpi: {pass1_system: typo}", "agip: {pass1_systm: typo}",
            "agip: {pass1_user: '{abstract}'}",
            "agip: {pass1_user: '{title} {abstract} {paper_text}'}",
            "agip: {pass1_user: '{title.__class__} {abstract}'}",
            "agip: {pass1_system: first, pass1_system: second}",
            "agip: {pass1_system: first}\nagip: {pass1_system: second}",
            "agip: [broken", "!!python/object:builtins.object {}",
        ]
        path = self.root / "invalid.yaml"
        with patch("core.llm_provider.LLMProvider") as provider:
            for content in cases:
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        load_prompts(path)
            provider.assert_not_called()
        with self.assertRaises(FileNotFoundError):
            load_prompts(self.root / "missing.yaml")

    def test_two_pass_default_and_custom_templates_reach_the_model(self):
        custom = self.catalog({"agip": {
            "pass1_system": 'CUSTOM_PLAN {{"output": "persona"}}',
            "pass1_user": "PLAN {title}: {abstract}",
            "pass2_system": "CUSTOM_REVIEW {persona}",
            "pass2_user": "REVIEW {title}: {paper_text}\n{patterns_block}",
        }})
        paper = {"_meta": {"title": "Synthetic title"}, "body": "PRIVATE_FULL_TEXT {literal braces}"}
        with patch("core.llm_provider.LLMProvider", FakeModel), patch.object(enhanced_two_pass, "_load_api_key", return_value="test-key"):
            enhanced_two_pass.run_enhanced_two_pass(paper, "ABSTRACT_ONLY", output_dir=self.root / "default")
            result = enhanced_two_pass.run_enhanced_two_pass(paper, "ABSTRACT_ONLY", output_dir=self.root / "custom", prompts=custom)
        default_calls = FakeModel.instances[0].calls
        custom_calls = FakeModel.instances[1].calls
        self.assertEqual(default_calls[0][0], load_prompts().text("agip.pass1_system"))
        self.assertEqual(custom_calls[0], ('CUSTOM_PLAN {"output": "persona"}', "PLAN Synthetic title: ABSTRACT_ONLY"))
        self.assertNotIn("PRIVATE_FULL_TEXT", custom_calls[0][1])
        self.assertEqual(custom_calls[1][0], "CUSTOM_REVIEW GENERATED_PERSONA")
        self.assertIn("PRIVATE_FULL_TEXT {literal braces}", custom_calls[1][1])
        self.assertEqual(result["meta"]["prompt_sha256"], custom.fingerprint("agip"))

    def test_base_critic_uses_the_same_optional_catalog(self):
        custom = self.catalog({"base_critic": {"system": "BASE_CUSTOM", "user": "{title}\n{paper_text}"}})
        with patch("core.llm_provider.LLMProvider", FakeModel):
            vanilla_flaw_finder.analyze_vanilla(
                {"_meta": {"title": "Title"}, "body": "Paper"}, api_key="test-key",
                output_dir=self.root / "base", prompts=custom,
            )
        self.assertEqual(FakeModel.instances[0].calls, [("BASE_CUSTOM", "Title\n=== BODY ===\nPaper")])

    def test_ablation_templates_are_selected_per_condition(self):
        custom = self.catalog({
            "agip": {"pass2_system": "PERSONA {persona}"},
            "ablation": {"neutral_system": "NEUTRAL", "generic_persona": "GENERIC", "checklist_system": "CHECKLIST {checklist}"},
        })
        build = persona_ablation.condition_system
        self.assertEqual(build("neutral", "correct", "donor", custom), "NEUTRAL")
        self.assertEqual(build("generic", "correct", "donor", custom), "PERSONA GENERIC")
        self.assertEqual(build("shuffled", "correct", "donor", custom), "PERSONA donor")
        self.assertEqual(build("checklist", "correct", "donor", custom), "CHECKLIST correct")

    def test_issue_judge_keeps_blinded_payload_in_custom_template(self):
        custom = self.catalog({"issue_judge": {"coverage_checklist": "CUSTOM_CHECKLIST", "user": "{coverage_checklist}\n{payload}"}})
        prompt = issue_matrix_pipeline.build_judge_prompt("Title", {}, "A", "B", "C", 100, custom)
        heading, payload = prompt.split("\n", 1)
        self.assertEqual(heading, "CUSTOM_CHECKLIST")
        self.assertEqual(json.loads(payload)["M2_review_full"], "A")

    def test_parallel_critics_receive_the_selected_catalog(self):
        custom = self.catalog({"agip": {"pass1_system": "Parallel planning"}})
        with patch.object(issue_matrix_pipeline, "run_or_load_e3", return_value={}) as e3, patch.object(issue_matrix_pipeline, "run_or_load_vanilla", return_value={}) as base:
            issue_matrix_pipeline.run_critics_parallel({}, self.root, self.root, {}, 10, 10, False, False, custom)
        self.assertIs(e3.call_args.args[-1], custom)
        self.assertEqual(base.call_count, 2)
        self.assertTrue(all(call.args[-1] is custom for call in base.call_args_list))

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

    def test_native_and_adapted_baseline_builders_accept_overrides(self):
        custom = self.catalog({
            "reviewer2": {"system": "R2_SYSTEM", "question_user": "{system}|{content}|{prior_block}", "review_user": "{system}|{content}|{questions}"},
            "deepreview": {"setup": "DEEP_START", "sections": "DEEP_END"},
            "baseline": {"prior": "PRIOR={prior}"},
        })
        self.assertEqual(reviewer2.question_prompt("PAPER", "PLAN", custom), "R2_SYSTEM|PAPER|PRIOR=PLAN")
        self.assertEqual(reviewer2.review_prompt("PAPER", "QUESTIONS", custom), "R2_SYSTEM|PAPER|QUESTIONS")
        self.assertEqual(deepreview_adapter.build_system_prompt("PLAN", custom), "DEEP_STARTPRIOR=PLANDEEP_END")

    def test_pooled_inventory_and_scoring_use_custom_prompts(self):
        custom = self.catalog({"pooled_judge": {
            "union_system": "CUSTOM_UNION", "union_user": "{title}\n{existing_topics}\n{sources}",
            "score_system": "CUSTOM_POOLED_SCORE", "score_user": "{title}\n{issues}\n{review_s1}\n{review_s2}",
        }})
        matrix = self.root / "matrix.json"
        matrix.write_text(json.dumps({"issues": [{"topic": "Synthetic concern", "severity": "core"}]}))
        paper = {"paper_id": "p1", "title": "Synthetic title", "baseline_matrix_path": str(matrix)}
        judge = Mock(model="fake-model")
        judge.complete.side_effect = [
            json.dumps({"issues": [{"topic": "Synthetic concern", "severity": "core"}]}),
            json.dumps({"issues": [{"issue_id": "I001", "s1": {"status": "Caught"}, "s2": {"status": "Missed"}}]}),
        ]
        with patch.object(pooled, "blinded_sources", return_value=([{"slot": "R1", "text": "Review"}], {"R1": "method"})):
            pooled.make_union(paper, run_dir=self.root, judge=judge, max_review_chars=100, force=False, prompts=custom)
        with patch.object(pooled, "load_review", side_effect=lambda run, pid, method, arm: arm):
            pooled.score_method(paper, "reviewer2", run_dir=self.root, judge=judge, max_review_chars=100, force=False, prompts=custom)
        first, second = judge.complete.call_args_list
        self.assertEqual(first.kwargs["system"], "CUSTOM_UNION")
        self.assertIn("Synthetic concern", first.kwargs["user"])
        self.assertEqual(second.kwargs["system"], "CUSTOM_POOLED_SCORE")
        self.assertIn("I001", second.kwargs["user"])

    def test_launcher_forwards_absolute_prompt_path(self):
        path = self.root / "custom.yaml"
        path.write_text("agip:\n  pass1_system: Custom\n")
        command = command_for("reviewer2_gpt54", "base", {"reviewer2_json": "input.json"}, self.root / "output.json", self.root / "endpoints.json", "all", False, path)
        self.assertEqual(command[-2:], ["--prompts", str(path.resolve())])

    def test_unrecorded_or_changed_prompt_cache_is_rejected(self):
        fingerprint = load_prompts().fingerprint("agip")
        check_cached_prompts({"meta": {"prompt_sha256": fingerprint}}, fingerprint)
        for record in ({}, {"prompt_sha256": "old"}):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, "Cached prompts"):
                check_cached_prompts(record, fingerprint)


if __name__ == "__main__":
    unittest.main()
