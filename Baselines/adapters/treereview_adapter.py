from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI
from pydantic import PrivateAttr

from common import load_prior, prior_block, read_json, run_artifact, write_json, load_prompts, add_prompt_argument, check_cached_prompts


BASELINES_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINES_ROOT.parent
TREE_REVIEW_ROOT = BASELINES_ROOT / "vendor" / "tree-review"
PROVENANCE_PATH = BASELINES_ROOT / "configs" / "provenance.json"
MODEL = "gpt-5.4"

sys.path.insert(0, str(TREE_REVIEW_ROOT))

from treereview.agents.answer_synthesizer import AnswerSynthesizer
from treereview.agents.question_generator import QuestionGenerator
from treereview.core import PipelineConfig, ReviewPipeline
from treereview.utility.context_ranker import ContextRanker
from treereview.utility.LLMClient import LLMClient as OfficialLLMClient
from treereview.utility.paper_loader import PaperLoader


class OpenAITreeReviewClient(OfficialLLMClient):
    """Preserve TreeReview's LLM interface while substituting the disclosed backbone."""

    _client: OpenAI = PrivateAttr()
    _prompt_tokens: int = PrivateAttr(default=0)
    _completion_tokens: int = PrivateAttr(default=0)
    _total_tokens: int = PrivateAttr(default=0)
    _calls: int = PrivateAttr(default=0)
    _api_elapsed_seconds: float = PrivateAttr(default=0.0)
    _prompt_suffix: str = PrivateAttr(default="")

    def __init__(self, prompt_suffix: str = "") -> None:
        super().__init__()
        self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=10)
        self._prompt_suffix = prompt_suffix

    def main(self, prompt: str) -> str:
        started = time.monotonic()
        response = self._client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt + self._prompt_suffix}],
            temperature=0.0,
            max_completion_tokens=32768,
        )
        self._api_elapsed_seconds += time.monotonic() - started
        usage = response.usage
        self._prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self._completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        self._total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
        self._calls += 1
        return response.choices[0].message.content or ""

    def usage(self, elapsed_seconds: float) -> dict[str, Any]:
        return {
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
            "total_tokens": self._total_tokens,
            "calls": self._calls,
            "api_elapsed_seconds": self._api_elapsed_seconds,
            "elapsed_seconds": elapsed_seconds,
        }


class PriorAwareContextRanker:
    """Condition the official ranker's retrieval query on the inspection prior."""

    def __init__(self, ranker: Any, prior: str) -> None:
        self._ranker = ranker
        self._prior = prior

    def rank_chunks(self, chunks: list[str], question: str, top_k: int = 5) -> list[str]:
        return self._ranker.rank_chunks(chunks, question + self._prior, top_k)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the official TreeReview full-review pipeline.")
    add_prompt_argument(parser)
    parser.add_argument("--paper-mmd", type=Path, required=True)
    parser.add_argument("--paper-id", required=True)
    parser.add_argument("--metadata-json", type=Path)
    parser.add_argument("--arm", choices=("base", "prior"), required=True)
    parser.add_argument("--prior-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument(
        "--prior-infusion",
        choices=("planning", "throughout"),
        default="planning",
        help="Inject the prior into question planning only or every generation and ranking stage.",
    )
    parser.add_argument("--planning-checkpoint-source", type=Path)
    args = parser.parse_args(argv)
    if args.arm == "prior" and args.prior_json is None:
        parser.error("--prior-json is required when --arm=prior")
    if args.arm == "base" and args.prior_json is not None:
        parser.error("--prior-json is only valid when --arm=prior")
    return args


def load_metadata(path: Path | None, paper_id: str) -> dict[str, Any] | None:
    if path is None:
        return None
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"Metadata in {path} must be a JSON object.")
    if paper_id in value:
        value = value[paper_id]
    if not isinstance(value, dict):
        raise ValueError(f"Metadata for paper {paper_id!r} must be a JSON object.")
    return value


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=TREE_REVIEW_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return read_json(PROVENANCE_PATH)["repositories"]["treereview"]["commit"]


def run(args: argparse.Namespace, context_ranker: Any | None = None) -> dict[str, Any] | None:
    prompts = load_prompts(getattr(args, "prompts", None))
    fingerprint = prompts.fingerprint("baseline")
    if args.output.exists() and not args.force:
        check_cached_prompts(read_json(args.output), fingerprint)
        print(f"Output already exists; skipping: {args.output}")
        return None

    checkpoint = args.output.with_suffix(args.output.suffix + ".checkpoint.json")
    prompt_context = checkpoint.with_suffix(checkpoint.suffix + ".prompts.json")
    if checkpoint.exists() and not args.force:
        check_cached_prompts(read_json(prompt_context) if prompt_context.exists() else {}, fingerprint)
    if args.planning_checkpoint_source:
        source_context = args.planning_checkpoint_source.with_suffix(args.planning_checkpoint_source.suffix + ".prompts.json")
        check_cached_prompts(read_json(source_context) if source_context.exists() else {}, fingerprint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.force:
        args.output.unlink(missing_ok=True)
        checkpoint.unlink(missing_ok=True)
    write_json(prompt_context, {"prompt_sha256": fingerprint})

    started = time.monotonic()
    metadata = load_metadata(args.metadata_json, args.paper_id)
    prior = load_prior(args.prior_json) if args.arm == "prior" else ""
    if not os.environ.get("OPENAI_API_KEY"):
        with args.config.open("r", encoding="utf-8") as handle:
            key = (yaml.safe_load(handle) or {}).get("api_keys", {}).get("openai", "")
        if not key:
            raise RuntimeError("Set OPENAI_API_KEY or configure api_keys.openai.")
        os.environ["OPENAI_API_KEY"] = key
    paper = PaperLoader(
        paper_id=args.paper_id,
        mmd_path=str(args.paper_mmd),
        metadata=metadata,
    ).get_paper()

    formatted_prior = prior_block(prior, prompts)
    throughout = args.arm == "prior" and args.prior_infusion == "throughout"
    llm = OpenAITreeReviewClient(prompt_suffix=formatted_prior if throughout else "")
    config = PipelineConfig()
    ranker = context_ranker or ContextRanker()
    if throughout:
        ranker = PriorAwareContextRanker(ranker, formatted_prior)
    pipeline = ReviewPipeline(
        paper=paper,
        question_generator=QuestionGenerator(
            llm=llm,
            inspection_prior=formatted_prior or None if not throughout else None,
        ),
        context_ranker=ranker,
        answer_synthesizer=AnswerSynthesizer(llm=llm),
        config=config,
        state_file=str(checkpoint),
    )

    review = pipeline.run()
    elapsed_seconds = time.monotonic() - started
    artifact = run_artifact(
        method="treereview",
        arm=args.arm,
        paper_path=args.paper_mmd,
        review=review,
        usage=llm.usage(elapsed_seconds),
        provenance={
            "commit": git_commit(),
            "model": MODEL,
            "pipeline": "official TreeReview full-review",
            "prior_infusion": args.prior_infusion if args.arm == "prior" else "none",
            "planning_checkpoint_source": (
                str(args.planning_checkpoint_source.resolve())
                if args.planning_checkpoint_source
                else None
            ),
            "backbone_substitution": (
                "The pinned TreeReview pipeline is unchanged, but its Gemini 2.0 Flash "
                "backend is replaced with GPT-5.4 and disclosed as an adaptation."
            ),
            "config": {
                "max_depth": config.max_depth,
                "retrieval_top_k": config.retrieval_top_k,
            },
        },
    )
    artifact["prompt_sha256"] = fingerprint
    write_json(args.output, artifact)
    return artifact


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
