"""Run same-backbone persona ablations on a stratified ICLR sample.

The Pass-2 user prompt and output schema are held fixed across conditions.
Only the system-side conditioning changes:

  correct   Existing E3 abstract-derived persona (cached; no API call)
  neutral   No persona or precomputed inspection plan
  generic   A fixed generic senior-reviewer persona
  shuffled  Another sampled paper's abstract-derived persona
  checklist The correct persona content reframed as a non-role checklist

The default pilot selects two papers per decision stratum at the 1/3 and 2/3
issue-count quantiles. Outputs are resumable and include per-call usage logs.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT, artifact_path
from core.prompts import PromptCatalog, load_prompts, add_prompt_argument, check_cached_prompts

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for path in (ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from paper_io import pdf_to_paper_json  # noqa: E402
from core.llm_provider import LLMProvider, clear_usage_context, set_usage_context  # noqa: E402
from enhanced_two_pass import (  # noqa: E402
    _flatten_paper_json,
    _parse_synthesis,
)

LOG = logging.getLogger(__name__)
STRATA = ("oral", "accepted", "conditional", "rejected")
DEFAULT_CONDITIONS = ("neutral", "generic", "shuffled", "checklist")





def safe_name(value: str, max_len: int = 90) -> str:
    cleaned = "".join(c for c in value if c.isalnum() or c in " _-").strip()
    return "_".join(cleaned.split())[:max_len] or "paper"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def api_key(config: dict[str, Any], provider: str) -> str:
    env_name = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(provider, "")
    return os.environ.get(env_name, "") or config.get("api_keys", {}).get(provider, "")


def quantile_indices(size: int, count: int) -> list[int]:
    if count < 1 or count > size:
        raise ValueError(f"Cannot select {count} items from stratum of size {size}.")
    return [
        min(size - 1, max(0, math.floor((rank + 1) * size / (count + 1))))
        for rank in range(count)
    ]


_LEGACY_ICLR_PREFIXES = (
    "/home/yashwardhan/code/Baseline testing/ICLR_dataset",
    "/home/yashwardhan/code/Baseline testing/ICLR_dataset/",
)


def resolve_paper_dir(paper_dir: str) -> str:
    """Rewrite legacy host paths onto the local ICLR_dataset checkout when needed."""
    path = Path(paper_dir)
    if path.exists():
        return str(path)
    for prefix in _LEGACY_ICLR_PREFIXES:
        if paper_dir.startswith(prefix.rstrip("/")):
            rewritten = paper_dir.replace(
                prefix.rstrip("/"),
                str(ARTIFACT_ROOT / "Datasets/ICLR"),
                1,
            )
            if Path(rewritten).exists():
                return rewritten
    local = ARTIFACT_ROOT / "Datasets/ICLR" / "data" / Path(paper_dir).parent.name / Path(paper_dir).name
    if local.exists():
        return str(local)
    return paper_dir


def enrich_corpus(corpus_csv: Path, baseline_dir: Path) -> list[dict[str, Any]]:
    with corpus_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    enriched: list[dict[str, Any]] = []
    for row in rows:
        matrices = sorted((baseline_dir / row["out_dir"]).glob("*_issue_matrix.json"))
        correct_runs = sorted((baseline_dir / row["out_dir"]).glob("*_enhanced_two_pass.json"))
        if not matrices or not correct_runs:
            continue
        matrix = load_json(matrices[-1])
        correct = load_json(correct_runs[-1])
        enriched.append(
            {
                **row,
                "paper_dir": resolve_paper_dir(row["paper_dir"]),
                "issue_count": len(matrix.get("issues", [])),
                "matrix_path": str(matrices[-1]),
                "correct_path": str(correct_runs[-1]),
                "paper_hash": matrix.get("paper_hash") or correct.get("meta", {}).get("paper_hash"),
            }
        )
    return enriched


def attach_shuffled_donors(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Deterministic derangement across the complete balanced sample.
    donor_personas = [
        load_json(Path(row["correct_path"]))["pass1_persona"]["text"] for row in selected
    ]
    donor_titles = [row["title"] for row in selected]
    for index, row in enumerate(selected):
        donor_index = (index + 1) % len(selected)
        row["shuffled_persona"] = donor_personas[donor_index]
        row["shuffled_donor_title"] = donor_titles[donor_index]
    return selected


def select_stratified(
    corpus_csv: Path,
    baseline_dir: Path,
    per_stratum: int,
) -> list[dict[str, Any]]:
    enriched = enrich_corpus(corpus_csv, baseline_dir)
    selected: list[dict[str, Any]] = []
    for stratum in STRATA:
        candidates = sorted(
            (row for row in enriched if row["stratum"] == stratum),
            key=lambda row: (row["issue_count"], row["title"]),
        )
        if len(candidates) < per_stratum:
            raise RuntimeError(
                f"Only {len(candidates)} cached papers available for {stratum}; "
                f"need {per_stratum}."
            )
        selected.extend(candidates[index] for index in quantile_indices(len(candidates), per_stratum))
    return attach_shuffled_donors(selected)


def select_by_paper_hashes(
    corpus_csv: Path,
    baseline_dir: Path,
    paper_hashes: list[str],
) -> list[dict[str, Any]]:
    wanted = list(dict.fromkeys(paper_hashes))
    enriched = {
        row["paper_hash"]: row
        for row in enrich_corpus(corpus_csv, baseline_dir)
        if row.get("paper_hash")
    }
    missing = [paper_hash for paper_hash in wanted if paper_hash not in enriched]
    if missing:
        raise RuntimeError(
            f"Missing cached E3/matrix artifacts for {len(missing)} paper hash(es): "
            f"{', '.join(missing[:5])}{'...' if len(missing) > 5 else ''}"
        )
    selected = [enriched[paper_hash] for paper_hash in wanted]
    for row in selected:
        paper_hash = row["paper_hash"]
        for rel in (
            Path("Results/frozen/baselines/reviewer2_gpt54_20_inputs") / paper_hash / "paper.txt",
            Path("Results/frozen/baselines/marg_s_additional_10_inputs") / paper_hash / "paper.txt",
        ):
            path = artifact_path(rel)
            if path.exists():
                row["paper_text"] = str(path)
                break
    return attach_shuffled_donors(selected)


def checklist_from_persona(persona: str) -> str:
    return (
        persona.replace("## CRITIC PERSONA", "## INSPECTION CHECKLIST")
        .replace("CRITIC PERSONA", "INSPECTION CHECKLIST")
    )


def condition_system(condition: str, correct_persona: str, shuffled_persona: str, prompts: PromptCatalog | None = None) -> str:
    prompts = prompts or load_prompts()
    if condition == "neutral":
        return prompts.render("ablation.neutral_system")
    if condition == "generic":
        return prompts.render("agip.pass2_system", persona=prompts.render("ablation.generic_persona"))
    if condition == "shuffled":
        return prompts.render("agip.pass2_system", persona=shuffled_persona)
    if condition == "checklist":
        return prompts.render("ablation.checklist_system",
            checklist=checklist_from_persona(correct_persona)
        )
    raise ValueError(f"Unknown condition: {condition}")


def load_paper_text(row: dict[str, Any]) -> str:
    """Prefer prepared critique study.txt; fall back to local PDF extraction."""
    for key in ("paper_text", "paper_txt", "paper_text_path"):
        candidate = row.get(key)
        if candidate and Path(candidate).exists():
            return Path(candidate).read_text(encoding="utf-8")
    paper_hash = row.get("paper_hash")
    if paper_hash:
        for rel in (
            Path("Results/frozen/baselines/reviewer2_gpt54_20_inputs") / paper_hash / "paper.txt",
            Path("Results/frozen/baselines/marg_s_additional_10_inputs") / paper_hash / "paper.txt",
        ):
            path = artifact_path(rel)
            if path.exists():
                return path.read_text(encoding="utf-8")
    pdf_path = Path(row["paper_dir"]) / "paper.pdf"
    paper_json = pdf_to_paper_json(pdf_path, row["title"])
    return _flatten_paper_json(paper_json)


def materialize_correct(row: dict[str, Any], paper_out: Path) -> Path:
    target = paper_out / "correct.json"
    if target.exists():
        return target
    cached = load_json(Path(row["correct_path"]))
    result = {
        "meta": {
            **cached.get("meta", {}),
            "condition": "correct",
            "source": "cached_e3",
        },
        "title": row["title"],
        "stratum": row["stratum"],
        "issue_count": row["issue_count"],
        "persona": cached.get("pass1_persona", {}).get("text", ""),
        "review": cached.get("pass2_review", {}).get("text", ""),
        "elapsed_sec": cached.get("total_elapsed_sec"),
        "synthesis": cached.get("synthesis", {}),
    }
    write_json(target, result)
    return target


def run_paper(
    row: dict[str, Any],
    *,
    output_dir: Path,
    run_id: str,
    config: dict[str, Any],
    provider: str,
    model: str,
    max_tokens: int,
    conditions: tuple[str, ...],
    force: bool,
    prompts: PromptCatalog | None = None,
) -> dict[str, Any]:
    prompts = prompts or load_prompts()
    set_usage_context(run_id, output_dir)
    try:
        paper_out = output_dir / run_id / "papers" / safe_name(row["title"])
        paper_out.mkdir(parents=True, exist_ok=True)
        correct_path = materialize_correct(row, paper_out)
        correct = load_json(correct_path)
        correct_persona = correct["persona"]

        paper_text = load_paper_text(row)
        user_prompt = prompts.render("agip.pass2_user",
            title=row["title"],
            paper_text=paper_text,
            patterns_block="",
        )
        key = api_key(config, provider)
        if not key:
            raise RuntimeError(f"Missing API key for {provider}.")
        llm = LLMProvider(
            provider=provider,
            model=model,
            api_key=key,
            temperature=0.0,
            max_tokens=max_tokens,
        )

        outputs = {"correct": str(correct_path)}
        for condition in conditions:
            target = paper_out / f"{condition}.json"
            if target.exists() and not force:
                check_cached_prompts(load_json(target), prompts.fingerprint("agip", "ablation"))
                LOG.info("Cached %s | %s", row["title"], condition)
                outputs[condition] = str(target)
                continue

            system_prompt = condition_system(
                condition,
                correct_persona=correct_persona,
                shuffled_persona=row["shuffled_persona"],
                prompts=prompts,
            )
            started = time.time()
            review = llm.complete(
                system=system_prompt,
                user=user_prompt,
                call_label=f"persona_ablation_{condition}",
            )
            elapsed = round(time.time() - started, 2)
            result = {
                "meta": {
                    "run_id": run_id,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "provider": provider,
                    "model": model,
                    "condition": condition,
                    "prompt_sha256": prompts.fingerprint("agip", "ablation"),
                    "paper_hash": row["paper_hash"],
                    "same_pass2_user_prompt": True,
                    "shuffled_donor_title": (
                        row["shuffled_donor_title"] if condition == "shuffled" else None
                    ),
                    "system_prompt_sha256": hashlib.sha256(
                        system_prompt.encode("utf-8")
                    ).hexdigest(),
                    "user_prompt_sha256": hashlib.sha256(
                        user_prompt.encode("utf-8")
                    ).hexdigest(),
                },
                "title": row["title"],
                "stratum": row["stratum"],
                "issue_count": row["issue_count"],
                "review": review,
                "elapsed_sec": elapsed,
                "char_count": len(review),
                "synthesis": _parse_synthesis(review),
            }
            write_json(target, result)
            outputs[condition] = str(target)
            LOG.info("Saved %s | %s | %.1fs", row["title"], condition, elapsed)

        return {
            "title": row["title"],
            "stratum": row["stratum"],
            "issue_count": row["issue_count"],
            "paper_dir": row["paper_dir"],
            "paper_hash": row["paper_hash"],
            "baseline_matrix_path": row["matrix_path"],
            "correct_source_path": row["correct_path"],
            "shuffled_donor_title": row["shuffled_donor_title"],
            "Results/generated": outputs,
        }
    finally:
        clear_usage_context()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_prompt_argument(parser)
    parser.add_argument(
        "--corpus-csv",
        type=Path,
        default=ARTIFACT_ROOT / "Results/frozen/legacy" / "issue_matrix_technical_report" / "corpus_100_papers.csv",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=ARTIFACT_ROOT / "Results/frozen/legacy" / "issue_matrix_pipeline_test",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ARTIFACT_ROOT / "Results/generated" / "persona_ablation",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--run-id", default="stratified_pilot_v1")
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument(
        "--all-corpus",
        action="store_true",
        help="Select every cached paper in the corpus, without stratified subsampling.",
    )
    parser.add_argument(
        "--paper-hashes-file",
        type=Path,
        default=None,
        help="Optional text/JSON file of paper hashes. When set, selects exactly those papers "
        "instead of stratified quantile sampling.",
    )
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=DEFAULT_CONDITIONS,
        default=list(DEFAULT_CONDITIONS),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--seed-from",
        type=Path,
        default=None,
        help="Optional prior persona-ablation run dir to copy matching paper outputs from.",
    )
    return parser.parse_args()


def load_paper_hashes(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty paper-hashes file: {path}")
    if path.suffix == ".json" or text[0] in "[{":
        payload = json.loads(text)
        if isinstance(payload, list):
            if payload and isinstance(payload[0], dict):
                return [str(item["paper_id"] if "paper_id" in item else item["paper_hash"]) for item in payload]
            return [str(item) for item in payload]
        if isinstance(payload, dict) and "papers" in payload:
            return [
                str(item.get("paper_id") or item.get("paper_hash"))
                for item in payload["papers"]
            ]
        raise ValueError(f"Unsupported JSON paper-hashes schema in {path}")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def seed_from_prior(run_dir: Path, seed_dir: Path) -> int:
    """Copy complete paper directories from a prior run when titles match."""
    src_papers = seed_dir / "papers"
    dst_papers = run_dir / "papers"
    if not src_papers.exists():
        return 0
    copied = 0
    for src in src_papers.iterdir():
        if not src.is_dir():
            continue
        dst = dst_papers / src.name
        needed = ["correct.json", "neutral.json", "generic.json", "shuffled.json", "checklist.json"]
        if all((src / name).exists() for name in needed) and not all((dst / name).exists() for name in needed):
            dst.mkdir(parents=True, exist_ok=True)
            for name in needed:
                target = dst / name
                if not target.exists():
                    target.write_text((src / name).read_text(encoding="utf-8"), encoding="utf-8")
            copied += 1
    return copied


def main() -> int:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.all_corpus and args.paper_hashes_file is not None:
        raise ValueError("--all-corpus and --paper-hashes-file are mutually exclusive")
    if args.all_corpus:
        selected = attach_shuffled_donors(enrich_corpus(args.corpus_csv, args.baseline_dir))
    elif args.paper_hashes_file is not None:
        selected = select_by_paper_hashes(
            args.corpus_csv,
            args.baseline_dir,
            load_paper_hashes(args.paper_hashes_file),
        )
    else:
        selected = select_stratified(args.corpus_csv, args.baseline_dir, args.per_stratum)
    run_dir = args.output_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    selection = [
        {
            key: row[key]
            for key in (
                "title",
                "stratum",
                "issue_count",
                "paper_dir",
                "paper_hash",
                "matrix_path",
                "correct_path",
                "shuffled_donor_title",
            )
        }
        for row in selected
    ]
    write_json(run_dir / "selection.json", selection)
    for row in selection:
        LOG.info(
            "Selected %-11s issues=%2d | %s",
            row["stratum"],
            row["issue_count"],
            row["title"],
        )
    if args.seed_from is not None:
        copied = seed_from_prior(run_dir, args.seed_from)
        LOG.info("Seeded %d paper directories from %s", copied, args.seed_from)
    if args.dry_run:
        return 0

    config = load_config(args.config)
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="ablation") as pool:
        futures = {
            pool.submit(
                run_paper,
                row,
                output_dir=args.output_dir,
                run_id=args.run_id,
                config=config,
                provider=args.provider,
                model=args.model,
                max_tokens=args.max_tokens,
                conditions=tuple(args.conditions),
                force=args.force,
                prompts=prompts,
            ): row["title"]
            for row in selected
        }
        for future in as_completed(futures):
            title = futures[future]
            try:
                records.append(future.result())
            except Exception:
                LOG.exception("Failed paper: %s", title)

    records.sort(key=lambda row: (STRATA.index(row["stratum"]), row["issue_count"], row["title"]))
    manifest = {
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": args.provider,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "conditions": ["correct", *args.conditions],
        "per_stratum": args.per_stratum,
        "papers_requested": len(selected),
        "papers_completed": len(records),
        "papers": records,
    }
    write_json(run_dir / "manifest.json", manifest)
    LOG.info("Completed %d/%d papers", len(records), len(selected))
    return 0 if len(records) == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
