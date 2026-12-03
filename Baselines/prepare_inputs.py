from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workspace_paths import ARTIFACT_ROOT

import argparse
import json
from typing import Any


BASELINES_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BASELINES_ROOT.parent
EXPERIMENT_DIR = REPO_ROOT / "Method" / "AGIP"
for path in (REPO_ROOT, EXPERIMENT_DIR, BASELINES_ROOT / "adapters"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common import file_sha256, write_json  # noqa: E402
from paper_io import pdf_to_paper_json  # noqa: E402


DEFAULT_SOURCE = ARTIFACT_ROOT / "Results/generated" / "persona_ablation" / "stratified_pilot_v1" / "manifest.json"
DEFAULT_OUTPUT = ARTIFACT_ROOT / "Datasets/baseline_inputs" / "pilot_inputs"


def safe_name(value: str) -> str:
    cleaned = "".join(character for character in value if character.isalnum() or character in " _-").strip()
    return "_".join(cleaned.split())[:100] or "paper"


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def prepare_paper(row: dict[str, Any], output_root: Path, force: bool) -> dict[str, Any]:
    paper_dir = Path(row["paper_dir"])
    pdf_path = paper_dir / "paper.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    slug = safe_name(row["title"])
    destination = output_root / slug
    text_path = destination / "paper.txt"
    reviewer2_path = destination / "reviewer2.json"
    mmd_path = destination / "paper.mmd"
    metadata_path = destination / "metadata.json"

    if force or not all(path.exists() for path in (text_path, reviewer2_path, mmd_path, metadata_path)):
        extracted = pdf_to_paper_json(pdf_path, row["title"])
        full_text = extracted["full_text"].strip()
        abstract_path = paper_dir / "abstract.txt"
        abstract = abstract_path.read_text(encoding="utf-8").strip() if abstract_path.exists() else ""

        destination.mkdir(parents=True, exist_ok=True)
        text_path.write_text(full_text + "\n", encoding="utf-8")
        reviewer2 = {
            "metadata": {
                "title": row["title"],
                "abstractText": abstract,
                "sections": [{"heading": "Full Paper", "text": full_text}],
            }
        }
        write_json(reviewer2_path, reviewer2)
        mmd_path.write_text(
            f"# {row['title']}\n\n## Abstract\n\n{abstract}\n\n## Paper\n\n{full_text}\n",
            encoding="utf-8",
        )
        write_json(metadata_path, {"title": row["title"], "abstract": abstract})

    return {
        "paper_id": row["paper_hash"],
        "title": row["title"],
        "stratum": row["stratum"],
        "issue_count": row["issue_count"],
        "pdf_path": str(pdf_path),
        "pdf_sha256": file_sha256(pdf_path),
        "paper_text": str(text_path),
        "paper_mmd": str(mmd_path),
        "reviewer2_json": str(reviewer2_path),
        "metadata_json": str(metadata_path),
        "prior_json": row["correct_source_path"],
        "baseline_matrix_path": row["baseline_matrix_path"],
        "text_characters": text_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare baseline inputs from a paper manifest.")
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = read_json(args.source_manifest)
    papers = [prepare_paper(row, args.output_dir, args.force) for row in source["papers"]]
    smoke = min(papers, key=lambda row: (row["text_characters"], row["paper_id"]))
    manifest_path = args.output_dir.parent / "pilot_manifest.json"
    write_json(
        manifest_path,
        {
            "source_manifest": str(args.source_manifest.resolve()),
            "papers": papers,
            "smoke_paper_id": smoke["paper_id"],
        },
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
