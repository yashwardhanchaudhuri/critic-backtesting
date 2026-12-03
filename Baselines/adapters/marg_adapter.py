from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import tiktoken
import yaml

try:
    from common import file_sha256, load_prior, prior_block, read_json, run_artifact, write_json, load_prompts, add_prompt_argument, check_cached_prompts
except ImportError:  # Support `python -m Baselines.adapters.marg_adapter`.
    from Baselines.adapters.common import file_sha256, load_prior, prior_block, read_json, run_artifact, write_json, load_prompts, add_prompt_argument, check_cached_prompts


BASELINES_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINES_ROOT.parent
REVIEW_WORKER = BASELINES_ROOT / "vendor" / "marg-reviewer" / "review_worker"
PROMPTS_PATH = REVIEW_WORKER / "review_prompts.json"


def _tokenizer(model: str) -> Any:
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def chunk_paper(text: str, model: str, chunk_size: int) -> list[str]:
    """Greedily pack paragraphs without exceeding the configured token target."""
    encoding = _tokenizer(model)
    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    separator_tokens = len(encoding.encode("\n\n"))

    for paragraph in paragraphs:
        tokens = encoding.encode(paragraph)
        if len(tokens) > chunk_size:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_tokens = 0
            chunks.extend(
                encoding.decode(tokens[start : start + chunk_size])
                for start in range(0, len(tokens), chunk_size)
            )
            continue

        added_tokens = len(tokens) + (separator_tokens if current else 0)
        if current and current_tokens + added_tokens > chunk_size:
            chunks.append("\n\n".join(current))
            current = []
            current_tokens = 0
            added_tokens = len(tokens)
        current.append(paragraph)
        current_tokens += added_tokens

    if current:
        chunks.append("\n\n".join(current))
    return [chunk for chunk in chunks if chunk.strip()]


def run(args: argparse.Namespace) -> dict[str, Any]:
    prompts = load_prompts(getattr(args, "prompts", None))
    fingerprint = prompts.fingerprint("baseline")
    started = time.monotonic()
    paper_path = args.paper_text.resolve()
    output_path = args.output.resolve()
    if output_path.exists() and not args.force:
        existing = read_json(output_path)
        check_cached_prompts(existing, fingerprint)
        existing_review = existing.get("review", {})
        if (
            int(existing.get("usage", {}).get("calls", 0) or 0) > 0
            and isinstance(existing_review, dict)
            and existing_review.get("all")
        ):
            return existing
    if args.arm == "prior" and args.prior_json is None:
        raise ValueError("--prior-json is required for the prior arm.")
    if args.arm == "base" and args.prior_json is not None:
        raise ValueError("--prior-json may only be used with --arm prior.")

    paper_text = paper_path.read_text(encoding="utf-8")
    if not paper_text.strip():
        raise ValueError(f"Paper text is empty: {paper_path}")
    if not os.environ.get("OPENAI_API_KEY"):
        with args.config.open("r", encoding="utf-8") as handle:
            key = (yaml.safe_load(handle) or {}).get("api_keys", {}).get("openai", "")
        if not key:
            raise RuntimeError("Set OPENAI_API_KEY or configure api_keys.openai.")
        os.environ["OPENAI_API_KEY"] = key

    all_config = read_json(PROMPTS_PATH)
    config = copy.deepcopy(all_config["configs"]["multi_agent_specialized"])
    config["gpt3_cache_db_path"] = all_config["gpt3_cache_db_path"]
    config["gpt_model"] = args.model
    config["use_modern_openai"] = True

    prior = load_prior(args.prior_json) if args.arm == "prior" else ""
    if prior:
        config["master_system_prompt_suffix"] = prior_block(prior, prompts)

    paper_chunks = chunk_paper(paper_text, args.model, config["paper_chunk_size"])

    sys.path.insert(0, str(REVIEW_WORKER))
    try:
        from aries.review_generation.multi_agent import GptChatBot
        from run_reviewgen import reviewgen_v26_specialized_multi_agent

        GptChatBot.reset_modern_usage()
        review_json = reviewgen_v26_specialized_multi_agent(
            config,
            paper_chunks,
            "",
            config["prompt_sets"],
            doc_id=paper_path.stem,
        )
        usage = GptChatBot.get_modern_usage()
        usage["elapsed_seconds"] = time.monotonic() - started
    finally:
        sys.path.remove(str(REVIEW_WORKER))

    review = json.loads(review_json)
    if int(usage.get("calls", 0) or 0) <= 0 or not review.get("all"):
        raise RuntimeError("MARG produced no substantive review after exhausting vendor retries.")
    artifact = run_artifact(
        method="marg_s",
        arm=args.arm,
        paper_path=paper_path,
        review=review,
        usage=usage,
        provenance={
            "model": args.model,
            "review_prompts_path": str(PROMPTS_PATH),
            "paper_chunk_size": config["paper_chunk_size"],
            "paper_chunk_count": len(paper_chunks),
            "prior_path": str(args.prior_json.resolve()) if args.prior_json else None,
            "prior_sha256": file_sha256(args.prior_json) if args.prior_json else None,
            "modern_openai": True,
            "temperature": 0,
            "top_p": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "seed": 20260714,
        },
    )
    artifact["prompt_sha256"] = fingerprint
    write_json(output_path, artifact)
    return artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the official specialized MARG-S reviewer.")
    add_prompt_argument(parser)
    parser.add_argument("--paper-text", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("base", "prior"))
    parser.add_argument("--prior-json", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    return parser.parse_args()


def main() -> None:
    artifact = run(parse_args())
    print(json.dumps(artifact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
