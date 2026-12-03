"""
End-to-end issue-matrix pipeline for one or more ICLR paper folders.

Pipeline:
  1. Resolve paper folder and parse paper.pdf once.
  2. Run or load cached E3 enhanced two-pass review.
  3. Run or load cached GPT-5.4 and Claude Opus 4.6 vanilla flaw-finder reviews.
  4. Load human reviews, meta-review, and decision from the paper folder.
  5. Ask a judge model to create a union-of-issues matrix.
  6. Save machine-readable JSON and a Markdown report.

The matrix uses stable labels:
  - status: "Caught" | "Partial" | "Missed"
  - best_rigour: "Human review" | "E3" | "GPT" | "Claude"

Usage:
  conda run -n resxiv python Method/AGIP/issue_matrix_pipeline.py \
    "Datasets/ICLR/data/accepted/SwiReasoning Switch-Thinking in Latent and Explicit for Pareto-Superior Reasoning LLMs"

  # Reuse existing model outputs, only regenerate matrix/analysis:
  conda run -n resxiv python Method/AGIP/issue_matrix_pipeline.py \
    "SwiReasoning" --skip-runs

  # Process multiple papers concurrently (4 papers at a time):
  conda run -n resxiv python Method/AGIP/issue_matrix_pipeline.py \
    "paper1" "paper2" "paper3" --workers 4
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT, artifact_path
from core.prompts import PromptCatalog, load_prompts, add_prompt_argument, check_cached_prompts

import argparse
import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for path in (ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from paper_io import pdf_to_paper_json  # noqa: E402
from enhanced_two_pass import run_enhanced_two_pass  # noqa: E402
from vanilla_flaw_finder import analyze_vanilla  # noqa: E402
from core.llm_provider import LLMProvider  # noqa: E402

STATUSES = ("Caught", "Partial", "Missed")
METHODS = ("Human review", "E3", "GPT", "Claude")
JUDGE_METHODS = ("M1", "M2", "M3", "M4")
JUDGE_TO_CANONICAL = {
    "M1": "Human review",
    "M2": "E3",
    "M3": "GPT",
    "M4": "Claude",
}
CANONICAL_ISSUE_KEYS = {
    "m1": "human_review",
    "m2": "e3",
    "m3": "gpt",
    "m4": "claude",
}
ANALYSIS_JUDGE_TO_CANONICAL = {
    "what_m1_added": "what_humans_added",
    "what_m2_added": "what_e3_added",
    "what_m3_added": "what_gpt_added",
    "what_m4_added": "what_claude_added",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    provider: str
    model: str
    method_label: str


GPT_VANILLA = ModelSpec("gpt_vanilla", "openai", "gpt-5.4", "GPT")
CLAUDE_VANILLA = ModelSpec("claude_vanilla", "anthropic", "claude-opus-4-6", "Claude")


def safe_name(value: str, max_len: int = 90) -> str:
    cleaned = "".join(c for c in value if c.isalnum() or c in " _-").strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:max_len] or "paper"


def load_root_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def api_key(config: dict[str, Any], provider: str) -> str:
    env_name = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(provider, "")
    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    return config.get("api_keys", {}).get(provider, "")


def resolve_paper_dir(paper_arg: str) -> Path:
    direct = Path(paper_arg).expanduser()
    if direct.exists() and direct.is_dir():
        return direct.resolve()

    # Try relative to repo root.
    rel = artifact_path(paper_arg).resolve()
    if rel.exists() and rel.is_dir():
        return rel

    # Search the unified ICLR dataset by case-insensitive substring.
    dataset_root = ARTIFACT_ROOT / "Datasets/ICLR" / "data"
    if dataset_root.exists():
        needle = paper_arg.lower()
        matches = [
            paper_dir
            for category in dataset_root.iterdir()
            if category.is_dir()
            for paper_dir in category.iterdir()
            if paper_dir.is_dir() and needle in paper_dir.name.lower()
        ]
        if len(matches) == 1:
            return matches[0].resolve()
        if len(matches) > 1:
            names = "\n".join(f"  - {m}" for m in matches[:10])
            raise FileNotFoundError(f"Multiple paper folders match '{paper_arg}':\n{names}")

    raise FileNotFoundError(f"Could not resolve paper folder: {paper_arg}")


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_title(paper_dir: Path) -> str:
    metadata = load_json(paper_dir / "metadata.json", {})
    return metadata.get("title") or paper_dir.name


def paper_hash(paper_json: dict[str, Any]) -> str:
    serialised = json.dumps(paper_json, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialised.encode()).hexdigest()[:16]


def critique_text(result: dict[str, Any], method: str) -> str:
    if method == "e3":
        return result.get("pass2_review", {}).get("text", "")
    critiques = result.get("critique", {}).get("critiques", {})
    if not critiques:
        return ""
    provider = next(iter(critiques))
    return critiques[provider].get("text", "")


def load_cached_json(pattern: str, output_dir: Path) -> dict[str, Any] | None:
    matches = sorted(output_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        return None
    log.info("Using cached output: %s", matches[0].name)
    return load_json(matches[0], {})


def run_or_load_e3(
    paper_json: dict[str, Any],
    paper_dir: Path,
    output_dir: Path,
    config: dict[str, Any],
    max_tokens: int,
    force_runs: bool,
    skip_runs: bool,
    prompts: PromptCatalog | None = None,
) -> dict[str, Any]:
    prompts = prompts or load_prompts()
    h = paper_hash(paper_json)
    pattern = f"{h}_openai_gpt-5.4_enhanced_two_pass.json"
    cached = load_cached_json(pattern, output_dir)
    if cached and not force_runs:
        check_cached_prompts(cached, prompts.fingerprint("agip"))
        return cached
    if skip_runs:
        raise FileNotFoundError(f"No cached E3 output found in {output_dir} for hash {h}")

    key = api_key(config, "openai")
    if not key:
        raise RuntimeError("Missing OpenAI API key for E3 run.")
    os.environ["OPENAI_API_KEY"] = key

    abstract_path = paper_dir / "abstract.txt"
    if abstract_path.exists():
        abstract = abstract_path.read_text(encoding="utf-8").strip()
    else:
        abstract = next(
            (v.strip()[:2000] for k, v in paper_json.items() if k != "_meta" and isinstance(v, str) and v.strip()),
            "",
        )

    log.info("Running E3 enhanced two-pass...")
    return run_enhanced_two_pass(
        paper_json=paper_json,
        abstract=abstract,
        provider="openai",
        model="gpt-5.4",
        output_dir=output_dir,
        max_tokens=max_tokens,
        prompts=prompts,
    )


def run_or_load_vanilla(
    paper_json: dict[str, Any],
    spec: ModelSpec,
    output_dir: Path,
    config: dict[str, Any],
    max_tokens: int,
    force_runs: bool,
    skip_runs: bool,
    prompts: PromptCatalog | None = None,
) -> dict[str, Any]:
    prompts = prompts or load_prompts()
    h = paper_hash(paper_json)
    model_slug = spec.model.replace("/", "_")
    pattern = f"{h}_{spec.provider}_{model_slug}_vanilla.json"
    cached = load_cached_json(pattern, output_dir)
    if cached and not force_runs:
        check_cached_prompts(cached, prompts.fingerprint("base_critic"))
        return cached
    if skip_runs:
        raise FileNotFoundError(f"No cached {spec.method_label} vanilla output found in {output_dir} for hash {h}")

    key = api_key(config, spec.provider)
    if not key:
        raise RuntimeError(f"Missing {spec.provider} API key for {spec.method_label} vanilla run.")

    log.info("Running vanilla flaw finder: %s/%s", spec.provider, spec.model)
    return analyze_vanilla(
        paper_json=paper_json,
        api_key=key,
        output_dir=output_dir,
        model=spec.model,
        provider=spec.provider,
        max_tokens=max_tokens,
        prompts=prompts,
    )


def load_human_bundle(paper_dir: Path) -> dict[str, Any]:
    return {
        "reviews": load_json(paper_dir / "reviews.json", []),
        "meta_review": load_json(paper_dir / "meta_review.json", []),
        "decision": load_json(paper_dir / "decision.json", {}),
        "metadata": load_json(paper_dir / "metadata.json", {}),
    }


def truncate_for_prompt(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return f"{head}\n\n[...TRUNCATED MIDDLE: {len(text) - len(head) - len(tail)} chars...]\n\n{tail}"





def build_judge_prompt(
    title: str,
    human_bundle: dict[str, Any],
    e3_text: str,
    gpt_text: str,
    claude_text: str,
    max_source_chars: int,
    prompts: PromptCatalog | None = None,
) -> str:
    prompts = prompts or load_prompts()
    payload = {
        "paper_title": title,
        "allowed_statuses": list(STATUSES),
        "allowed_best_rigour": list(JUDGE_METHODS),
        "M1_reviews_and_decision_record": human_bundle,
        "M2_review_full": truncate_for_prompt(e3_text, max_source_chars),
        "M3_review_full": truncate_for_prompt(gpt_text, max_source_chars),
        "M4_review_full": truncate_for_prompt(claude_text, max_source_chars),
    }
    return prompts.render("issue_judge.user", coverage_checklist=prompts.render("issue_judge.coverage_checklist"), payload=json.dumps(payload, indent=2, ensure_ascii=False))


def extract_json_object(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        raise


def validate_judge_matrix(matrix: dict[str, Any]) -> None:
    issues = matrix.get("issues", [])
    if not isinstance(issues, list) or not issues:
        raise ValueError("Matrix has no issues.")
    for i, issue in enumerate(issues, 1):
        best = issue.get("best_rigour")
        if best not in JUDGE_METHODS:
            raise ValueError(f"Issue {i} has invalid best_rigour: {best}")
        for key in CANONICAL_ISSUE_KEYS:
            status = issue.get(key, {}).get("status")
            if status not in STATUSES:
                raise ValueError(f"Issue {i} has invalid {key}.status: {status}")


def denormalize_matrix(matrix: dict[str, Any]) -> dict[str, Any]:
    """Map blinded M1–M4 judge labels back to canonical method names for storage."""
    out = dict(matrix)
    summary = dict(out.get("summary", {}))
    judge_counts = summary.get("best_rigour_counts", {})
    summary["best_rigour_counts"] = {
        JUDGE_TO_CANONICAL[k]: judge_counts.get(k, 0) for k in JUDGE_METHODS
    }
    out["summary"] = summary

    canonical_issues: list[dict[str, Any]] = []
    for issue in out.get("issues", []):
        canonical_issues.append(
            {
                "topic": issue.get("topic", ""),
                "severity": issue.get("severity", ""),
                "human_review": issue.get("m1", {}),
                "e3": issue.get("m2", {}),
                "gpt": issue.get("m3", {}),
                "claude": issue.get("m4", {}),
                "best_rigour": JUDGE_TO_CANONICAL[issue["best_rigour"]],
            }
        )
    out["issues"] = canonical_issues

    analysis = dict(out.get("analysis", {}))
    canonical_analysis: dict[str, Any] = {}
    for judge_key, canon_key in ANALYSIS_JUDGE_TO_CANONICAL.items():
        if judge_key in analysis:
            canonical_analysis[canon_key] = analysis[judge_key]
    if "prompt_lessons" in analysis:
        canonical_analysis["prompt_lessons"] = analysis["prompt_lessons"]
    out["analysis"] = canonical_analysis
    return out


def validate_matrix(matrix: dict[str, Any]) -> None:
    issues = matrix.get("issues", [])
    if not isinstance(issues, list) or not issues:
        raise ValueError("Matrix has no issues.")
    for i, issue in enumerate(issues, 1):
        best = issue.get("best_rigour")
        if best not in METHODS:
            raise ValueError(f"Issue {i} has invalid best_rigour: {best}")
        for key in ("human_review", "e3", "gpt", "claude"):
            status = issue.get(key, {}).get("status")
            if status not in STATUSES:
                raise ValueError(f"Issue {i} has invalid {key}.status: {status}")


def build_issue_matrix(
    title: str,
    human_bundle: dict[str, Any],
    e3_text: str,
    gpt_text: str,
    claude_text: str,
    config: dict[str, Any],
    judge_provider: str,
    judge_model: str,
    judge_max_tokens: int,
    max_source_chars: int,
    prompts: PromptCatalog | None = None,
) -> dict[str, Any]:
    prompts = prompts or load_prompts()
    key = api_key(config, judge_provider)
    if not key:
        raise RuntimeError(f"Missing {judge_provider} API key for judge model.")
    llm = LLMProvider(
        provider=judge_provider,
        model=judge_model,
        api_key=key,
        temperature=0.0,
        max_tokens=judge_max_tokens,
    )
    system = prompts.render("issue_judge.system")
    prompt = build_judge_prompt(
        title=title,
        human_bundle=human_bundle,
        e3_text=e3_text,
        gpt_text=gpt_text,
        claude_text=claude_text,
        max_source_chars=max_source_chars,
        prompts=prompts,
    )
    raw = llm.complete(system=system, user=prompt, call_label="issue_matrix_judge")
    judge_matrix = extract_json_object(raw)
    validate_judge_matrix(judge_matrix)
    matrix = denormalize_matrix(judge_matrix)
    validate_matrix(matrix)
    return matrix


def md_cell(value: str) -> str:
    return value.replace("\n", "<br>").replace("|", "\\|")


def render_markdown(matrix: dict[str, Any], source_paths: dict[str, str]) -> str:
    lines: list[str] = []
    title = matrix.get("paper_title", "Unknown paper")
    lines.append(f"# Issue Matrix: {title}")
    lines.append("")
    if matrix.get("decision"):
        lines.append(f"Decision: **{matrix['decision']}**")
        lines.append("")
    summary = matrix.get("summary", {})
    if summary.get("short_takeaway"):
        lines.append(summary["short_takeaway"])
        lines.append("")
    counts = summary.get("best_rigour_counts", {})
    if counts:
        lines.append("## Best Rigour Counts")
        lines.append("")
        lines.append("| Method | Count |")
        lines.append("|---|---:|")
        for method in METHODS:
            lines.append(f"| {method} | {counts.get(method, 0)} |")
        lines.append("")

    lines.append("## Matrix")
    lines.append("")
    lines.append("| Topic | Human review | E3 | GPT | Claude | Best rigour |")
    lines.append("|---|---|---|---|---|---|")
    for issue in matrix.get("issues", []):
        row = [
            md_cell(issue.get("topic", "")),
            md_cell(f"{issue['human_review']['status']}: {issue['human_review'].get('note', '')}"),
            md_cell(f"{issue['e3']['status']}: {issue['e3'].get('note', '')}"),
            md_cell(f"{issue['gpt']['status']}: {issue['gpt'].get('note', '')}"),
            md_cell(f"{issue['claude']['status']}: {issue['claude'].get('note', '')}"),
            md_cell(issue.get("best_rigour", "")),
        ]
        lines.append("| " + " | ".join(row) + " |")

    analysis = matrix.get("analysis", {})
    if analysis:
        lines.append("")
        lines.append("## Analysis")
        lines.append("")
        for key in ("what_e3_added", "what_gpt_added", "what_claude_added", "what_humans_added"):
            if analysis.get(key):
                label = key.replace("_", " ").title()
                lines.append(f"### {label}")
                lines.append("")
                lines.append(analysis[key])
                lines.append("")
        lessons = analysis.get("prompt_lessons", [])
        if lessons:
            lines.append("### Prompt Lessons")
            lines.append("")
            for lesson in lessons:
                lines.append(f"- {lesson}")
            lines.append("")

    lines.append("## Source Files")
    lines.append("")
    for label, path in source_paths.items():
        lines.append(f"- **{label}:** `{path}`")
    lines.append("")
    return "\n".join(lines)


def run_critics_parallel(
    paper_json: dict[str, Any],
    paper_dir: Path,
    output_dir: Path,
    config: dict[str, Any],
    e3_max_tokens: int,
    vanilla_max_tokens: int,
    force_runs: bool,
    skip_runs: bool,
    prompts: PromptCatalog | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run or load E3, GPT vanilla, and Claude vanilla concurrently."""
    prompts = prompts or load_prompts()
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="critic") as pool:
        e3_future = pool.submit(
            run_or_load_e3,
            paper_json,
            paper_dir,
            output_dir,
            config,
            e3_max_tokens,
            force_runs,
            skip_runs,
            prompts,
        )
        gpt_future = pool.submit(
            run_or_load_vanilla,
            paper_json,
            GPT_VANILLA,
            output_dir,
            config,
            vanilla_max_tokens,
            force_runs,
            skip_runs,
            prompts,
        )
        claude_future = pool.submit(
            run_or_load_vanilla,
            paper_json,
            CLAUDE_VANILLA,
            output_dir,
            config,
            vanilla_max_tokens,
            force_runs,
            skip_runs,
            prompts,
        )
        return e3_future.result(), gpt_future.result(), claude_future.result()


def process_paper(args: argparse.Namespace, paper_arg: str, config: dict[str, Any], prompts: PromptCatalog | None = None) -> Path:
    prompts = prompts or load_prompts()
    paper_dir = resolve_paper_dir(paper_arg)
    title = load_title(paper_dir)
    output_dir = Path(args.output_dir) / safe_name(title)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info("Paper: %s", title)
    log.info("Dir  : %s", paper_dir)
    log.info("Out  : %s", output_dir)

    paper_json = pdf_to_paper_json(paper_dir / "paper.pdf", title)
    h = paper_hash(paper_json)

    e3, gpt, claude = run_critics_parallel(
        paper_json=paper_json,
        paper_dir=paper_dir,
        output_dir=output_dir,
        config=config,
        e3_max_tokens=args.e3_max_tokens,
        vanilla_max_tokens=args.vanilla_max_tokens,
        force_runs=args.force_runs,
        skip_runs=args.skip_runs,
        prompts=prompts,
    )

    human_bundle = load_human_bundle(paper_dir)
    matrix = build_issue_matrix(
        title=title,
        human_bundle=human_bundle,
        e3_text=critique_text(e3, "e3"),
        gpt_text=critique_text(gpt, "gpt"),
        claude_text=critique_text(claude, "claude"),
        config=config,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        judge_max_tokens=args.judge_max_tokens,
        max_source_chars=args.max_source_chars,
        prompts=prompts,
    )

    matrix.setdefault("paper_title", title)
    matrix["paper_hash"] = h
    matrix["paper_dir"] = str(paper_dir)
    matrix["generated_at"] = datetime.now(timezone.utc).isoformat()
    matrix["prompt_sha256"] = prompts.fingerprint("agip", "base_critic", "issue_judge")
    matrix["status_vocabulary"] = list(STATUSES)
    matrix["best_rigour_vocabulary"] = list(METHODS)
    matrix["judge_method_mapping"] = dict(JUDGE_TO_CANONICAL)
    matrix["source_files"] = {
        "e3": str(output_dir / f"{h}_openai_gpt-5.4_enhanced_two_pass.json"),
        "gpt": str(output_dir / f"{h}_openai_gpt-5.4_vanilla.json"),
        "claude": str(output_dir / f"{h}_anthropic_claude-opus-4-6_vanilla.json"),
        "human_reviews": str(paper_dir / "reviews.json"),
        "meta_review": str(paper_dir / "meta_review.json"),
        "decision": str(paper_dir / "decision.json"),
    }

    json_path = output_dir / f"{h}_issue_matrix.json"
    md_path = output_dir / f"{h}_issue_matrix.md"
    json_path.write_text(json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(matrix, matrix["source_files"]), encoding="utf-8")
    log.info("Saved matrix JSON: %s", json_path)
    log.info("Saved matrix MD  : %s", md_path)
    return json_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reviews and create judged issue-matrix reports.")
    add_prompt_argument(parser)
    parser.add_argument("papers", nargs="+", help="Paper folder paths or substring matches under Datasets/ICLR/data")
    parser.add_argument(
        "--output-dir",
        default=str(ARTIFACT_ROOT / "Results/generated" / "issue_matrix_pipeline"),
        help="Base output directory. Each paper gets a subfolder.",
    )
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Root config.yaml with API keys")
    parser.add_argument("--force-runs", action="store_true", help="Rerun E3 and vanilla reviews even if cached")
    parser.add_argument("--skip-runs", action="store_true", help="Require cached reviews; only regenerate matrix")
    parser.add_argument("--e3-max-tokens", type=int, default=50000)
    parser.add_argument("--vanilla-max-tokens", type=int, default=16000)
    parser.add_argument("--judge-provider", default="openai")
    parser.add_argument("--judge-model", default="gpt-5.5")
    parser.add_argument("--judge-max-tokens", type=int, default=32000)
    parser.add_argument(
        "--max-source-chars",
        type=int,
        default=70000,
        help="Per-model source review chars sent to judge. Large reviews are middle-truncated.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of papers to process concurrently (default: 4). Use 1 for sequential.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    if args.force_runs and args.skip_runs:
        raise SystemExit("--force-runs and --skip-runs cannot be used together.")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1.")

    config = load_root_config(Path(args.config))
    start = time.time()
    saved: list[Path] = []
    failures: list[tuple[str, Exception]] = []

    if args.workers == 1 or len(args.papers) == 1:
        for paper_arg in args.papers:
            try:
                saved.append(process_paper(args, paper_arg, config, prompts))
            except Exception as exc:
                failures.append((paper_arg, exc))
                log.error("Failed paper %r: %s", paper_arg, exc)
    else:
        log.info("Processing %d paper(s) with %d worker(s)", len(args.papers), args.workers)
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="paper") as pool:
            futures = {
                pool.submit(process_paper, args, paper_arg, config, prompts): paper_arg
                for paper_arg in args.papers
            }
            for future in as_completed(futures):
                paper_arg = futures[future]
                try:
                    saved.append(future.result())
                except Exception as exc:
                    failures.append((paper_arg, exc))
                    log.error("Failed paper %r: %s", paper_arg, exc)

    elapsed = time.time() - start
    log.info("Completed %d/%d paper(s) in %.1fs", len(saved), len(args.papers), elapsed)
    for path in sorted(saved):
        log.info("Matrix: %s", path)
    if failures:
        log.error("%d paper(s) failed:", len(failures))
        for paper_arg, exc in failures:
            log.error("  %r: %s", paper_arg, exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
