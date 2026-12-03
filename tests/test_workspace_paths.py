"""Check external working-directory configuration in a fresh interpreter."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
VARIABLE = "CRITIC_ARTIFACT_DIR"


class WorkspacePathTests(unittest.TestCase):
    def run_python(self, code, artifact_dir=None):
        environment = os.environ.copy()
        environment.pop(VARIABLE, None)
        if artifact_dir is not None:
            environment[VARIABLE] = str(artifact_dir)
        environment["PYTHONPATH"] = str(ROOT)
        return subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT.parent, env=environment,
            capture_output=True, text=True,
        )

    def test_default_is_outside_checkout(self):
        result = self.run_python("from workspace_paths import ARTIFACT_ROOT; print(ARTIFACT_ROOT)")
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = Path(result.stdout.strip())
        self.assertFalse(actual.is_relative_to(ROOT))
        self.assertEqual(actual, ROOT.parent / "research-artifacts/critic-backtesting")

    def test_override_resolves_inputs_independently_of_cwd(self):
        with tempfile.TemporaryDirectory() as folder:
            code = (
                "from workspace_paths import artifact_path; "
                "print(artifact_path('Datasets/input.jsonl')); "
                "print(artifact_path('/absolute/input.jsonl'))"
            )
            result = self.run_python(code, folder)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [
                str(Path(folder) / "Datasets/input.jsonl"), "/absolute/input.jsonl",
            ])

    def test_override_inside_checkout_is_rejected(self):
        result = self.run_python("import workspace_paths", ROOT / "Results")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must point outside", result.stderr)


if __name__ == "__main__":
    unittest.main()
