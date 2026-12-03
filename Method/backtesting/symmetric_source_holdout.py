#!/usr/bin/env python3
"""Symmetric source-holdout review backtesting.

For each paper and each source, this program constructs a frozen inventory from
all remaining sources and asks a method-blinded judge whether the held-out
critique catches each concern. Missing source outputs are rejected: this release
entry point performs no imputation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT
from core.prompts import PromptCatalog, load_prompts, add_prompt_argument

import argparse
import hashlib
import json
import random
import re
import statistics
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from core.config import load_config  # noqa: E402
from core.llm_provider import LLMProvider  # noqa: E402





def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_prompt_argument(parser)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_ROOT / "Results/generated/source_holdout")
    parser.add_argument("--config", type=Path, default=PACKAGE_ROOT / "config.yaml")
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Check every input without API calls or output writes.")
    return parser.parse_args()


def extract_json(raw: str) -> Any:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
        if not starts:
            raise ValueError("Judge response contains no JSON value")
        start = min(starts)
        close = "}" if text[start] == "{" else "]"
        end = text.rfind(close)
        if end < start:
            raise ValueError("Judge response contains incomplete JSON")
        return json.loads(text[start : end + 1])


def read_source(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing source output: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty source output: {path}")
    if path.suffix.lower() == ".json":
        value = json.loads(text)
        if not value:
            raise ValueError(f"Empty source output: {path}")
        return json.dumps(value, ensure_ascii=False)
    return text


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Validate the complete paired cohort before any provider can be called."""
    papers = json.loads(path.read_text(encoding="utf-8")).get("papers", [])
    if not papers:
        raise ValueError("Manifest has no papers")
    seen = set()
    expected_sources = None
    prepared = []
    for paper in papers:
        paper_id = str(paper["paper_id"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", paper_id) or paper_id in seen:
            raise ValueError(f"Invalid or duplicate paper ID: {paper_id}")
        seen.add(paper_id)
        paths = paper.get("sources", {})
        if len(paths) < 2 or any(not name.strip() for name in paths):
            raise ValueError(f"{paper_id} requires at least two named sources")
        sources = set(paths)
        if expected_sources is not None and sources != expected_sources:
            raise ValueError(f"Unpaired source set for {paper_id}")
        expected_sources = sources
        names = [re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") for name in paths]
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError(f"Source names produce colliding output filenames for {paper_id}")
        texts = {name: read_source((path.parent / source).resolve()) for name, source in paths.items()}
        prepared.append({"paper_id": paper_id, "title": str(paper.get("title", "")), "sources": texts})
    return prepared


def blinded_order(paper_id: str, holdout: str, contributors: list[str]) -> list[str]:
    seed = int(hashlib.sha256(f"{paper_id}|{holdout}".encode()).hexdigest()[:16], 16)
    ordered = list(contributors)
    random.Random(seed).shuffle(ordered)
    return ordered


def provider_from_config(config_path: Path) -> LLMProvider:
    config = load_config(config_path)
    return LLMProvider.from_config(config, config.analysis.llm)


def build_inventory(
    provider: LLMProvider,
    paper_id: str,
    title: str,
    holdout: str,
    sources: dict[str, str],
    prompts: PromptCatalog | None = None,
) -> dict[str, Any]:
    prompts = prompts or load_prompts()
    contributors = blinded_order(paper_id, holdout, [s for s in sources if s != holdout])
    blocks = [f"SOURCE M{i + 1}\n{sources[name]}" for i, name in enumerate(contributors)]
    prompt = prompts.render("source_holdout.inventory_user", paper_id=paper_id, title=title, sources="\n".join(blocks))
    payload = extract_json(provider.complete(prompts.render("source_holdout.inventory_system"), prompt, call_label="holdout_inventory"))
    concerns = payload.get("concerns") if isinstance(payload, dict) else None
    if not isinstance(concerns, list) or not concerns:
        raise ValueError(f"No concerns returned for {paper_id}/{holdout}")
    ids = [str(item.get("id", "")) for item in concerns]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Inventory concern IDs must be nonempty and unique")
    return {
        "paper_id": paper_id,
        "title": title,
        "held_out_source": holdout,
        "blinded_contributor_count": len(contributors),
        "concerns": concerns,
    }


def score_holdout(
    provider: LLMProvider,
    inventory: dict[str, Any],
    held_out_text: str,
    prompts: PromptCatalog | None = None,
) -> dict[str, Any]:
    prompts = prompts or load_prompts()
    prompt = prompts.render("source_holdout.score_user", concerns=json.dumps(inventory["concerns"], ensure_ascii=False), held_out_text=held_out_text)
    payload = extract_json(provider.complete(prompts.render("source_holdout.score_system"), prompt, call_label="holdout_score"))
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Scoring response has no rows list")
    expected = {str(item["id"]) for item in inventory["concerns"]}
    received = {str(row.get("id")) for row in rows}
    if received != expected or len(rows) != len(expected):
        raise ValueError(f"Scoring IDs differ from frozen inventory: expected {len(expected)}, got {len(received)}")
    allowed = {"CAUGHT", "PARTIAL", "MISSED"}
    for row in rows:
        row["label"] = str(row.get("label", "")).upper()
        if row["label"] not in allowed:
            raise ValueError(f"Invalid label for {row.get('id')}: {row['label']}")
    return {"rows": rows, "metrics": metrics(rows)}


def metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    n = len(rows)
    if not n or any(row.get("label") not in {"CAUGHT", "PARTIAL", "MISSED"} for row in rows):
        raise ValueError("Coverage requires nonempty, valid concern judgments")
    counts = {label: sum(row["label"] == label for row in rows) for label in ("CAUGHT", "PARTIAL", "MISSED")}
    return {
        "n": n,
        "caught": counts["CAUGHT"],
        "partial": counts["PARTIAL"],
        "missed": counts["MISSED"],
        "strict": counts["CAUGHT"] / n,
        "hit": (counts["CAUGHT"] + counts["PARTIAL"]) / n,
        "weighted": (counts["CAUGHT"] + 0.5 * counts["PARTIAL"]) / n,
    }


def bootstrap_ci(values: list[float], draws: int, seed: int = 27) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]]


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    manifest_path = args.manifest.resolve()
    papers = load_manifest(manifest_path)
    if args.bootstrap_draws < 1:
        raise ValueError("bootstrap-draws must be positive")
    if args.validate_only:
        print(f"Validated {len(papers)} papers and {len(papers[0]['sources'])} paired sources; no API calls.")
        return
    frozen = (ARTIFACT_ROOT / "Results/frozen").resolve()
    if args.output_dir.resolve() == frozen or frozen in args.output_dir.resolve().parents:
        raise ValueError("Output must be outside Results/frozen")
    config_sha256 = hashlib.sha256(args.config.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for paper in papers:
        paper_id = str(paper["paper_id"])
        title = str(paper.get("title", ""))
        source_texts = paper["sources"]
        input_sha256 = hashlib.sha256((json.dumps(paper, sort_keys=True) + config_sha256 + prompts.fingerprint("source_holdout")).encode()).hexdigest()
        for holdout in source_texts:
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", holdout).strip("_")
            out_path = args.output_dir / f"{paper_id}__{safe}.json"
            if out_path.exists() and not args.force:
                record = json.loads(out_path.read_text(encoding="utf-8"))
                if record.get("input_sha256") != input_sha256:
                    raise ValueError(f"Cached inputs changed for {out_path}; use a fresh output directory or --force")
            else:
                provider = provider_from_config(args.config)
                inventory = build_inventory(provider, paper_id, title, holdout, source_texts, prompts)
                scored = score_holdout(provider, inventory, source_texts[holdout], prompts)
                record = {**inventory, **scored, "input_sha256": input_sha256,
                          "prompt_sha256": prompts.fingerprint("source_holdout")}
                out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            records.append(record)

    summary: dict[str, Any] = {"sources": {}, "paper_source_records": len(records)}
    for source in sorted({r["held_out_source"] for r in records}):
        source_records = [r for r in records if r["held_out_source"] == source]
        entry: dict[str, Any] = {"papers": len(source_records)}
        for key in ("strict", "hit", "weighted"):
            values = [float(r["metrics"][key]) for r in source_records]
            entry[key] = statistics.fmean(values)
            entry[f"{key}_bootstrap_95ci"] = bootstrap_ci(values, args.bootstrap_draws)
        summary["sources"][source] = entry
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
