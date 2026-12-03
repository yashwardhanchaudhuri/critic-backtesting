from __future__ import annotations

import argparse
from common import PromptCatalog, load_prompts, add_prompt_argument, check_cached_prompts
from pathlib import Path

from common import (
    DEFAULT_ENDPOINTS,
    chat_completion,
    load_endpoints,
    load_prior,
    prior_block,
    read_json,
    run_artifact,
    write_json,
)


DEFAULT_PROVENANCE = Path(__file__).resolve().parents[1] / "configs" / "provenance.json"


def build_system_prompt(prior: str, prompts: PromptCatalog | None = None) -> str:
    prompts = prompts or load_prompts()
    return prompts.render("deepreview.setup") + prior_block(prior, prompts) + prompts.render("deepreview.sections")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DeepReviewer Standard Mode.")
    add_prompt_argument(parser)
    parser.add_argument("--paper-text", type=Path, required=True)
    parser.add_argument("--arm", choices=("base", "prior"), required=True)
    parser.add_argument("--prior-json", type=Path)
    parser.add_argument("--endpoints", type=Path, default=DEFAULT_ENDPOINTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=35_000)
    args = parser.parse_args()
    if args.arm == "prior" and args.prior_json is None:
        parser.error("--prior-json is required when --arm prior")
    return args


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    fingerprint = prompts.fingerprint("deepreview", "baseline")
    if args.output.exists() and not args.force:
        check_cached_prompts(read_json(args.output), fingerprint)
        return

    paper_text = args.paper_text.read_text(encoding="utf-8")
    prior = load_prior(args.prior_json) if args.arm == "prior" else ""
    system_prompt = build_system_prompt(prior, prompts)
    user_prompt = prompts.render("deepreview.user", paper_text=paper_text)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    endpoint = load_endpoints(args.endpoints)["deepreview"]
    completion = chat_completion(
        endpoint,
        messages,
        max_tokens=args.max_tokens,
        temperature=0.4,
    )
    source = read_json(DEFAULT_PROVENANCE)["repositories"]["deepreview"]
    artifact = run_artifact(
        method="deepreview",
        arm=args.arm,
        paper_path=args.paper_text,
        review={"raw_text": completion.text},
        usage={**completion.usage, "elapsed_seconds": completion.elapsed_seconds},
        provenance={
            "repository": source["url"],
            "commit": source["commit"],
            "model": endpoint.model,
            "endpoint": endpoint.name,
            "mode": "Standard Mode",
            "reviewer_count": 4,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": 0.4,
            "max_tokens": args.max_tokens,
        },
    )
    artifact["prompt_sha256"] = fingerprint
    write_json(args.output, artifact)


if __name__ == "__main__":
    main()
