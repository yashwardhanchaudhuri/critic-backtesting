from __future__ import annotations

import argparse
from common import PromptCatalog, load_prompts, add_prompt_argument, check_cached_prompts
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from common import (
    DEFAULT_ENDPOINTS,
    Endpoint,
    file_sha256,
    load_endpoints,
    load_prior,
    prior_block,
    read_json,
    run_artifact,
    write_json,
)


OFFICIAL_COMMIT = "59384074a5bba6c497363b25762a99ce6789d3eb"
PROMPT_MODEL = "GitBag/Reviewer2_Mp"
REVIEW_MODEL = "GitBag/Reviewer2_Mr"
GENERATION = {
    "temperature": 0.7,
    "top_p": 0.7,
    "max_tokens": 1024,
    "seed": 20260714,
    "extra_body": {"top_k": 50, "repetition_penalty": 1.13},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Reviewer2 base or +prior benchmark arm.")
    add_prompt_argument(parser)
    parser.add_argument("--paper-json", type=Path, required=True)
    parser.add_argument("--arm", choices=("base", "prior"), required=True)
    parser.add_argument(
        "--stage",
        choices=("all", "questions", "review"),
        default="all",
        help="Run both stages or checkpoint one stage for sequential model serving.",
    )
    parser.add_argument("--prior-json", type=Path)
    parser.add_argument("--endpoints", type=Path, default=DEFAULT_ENDPOINTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.arm == "prior" and args.prior_json is None:
        parser.error("--prior-json is required when --arm=prior")
    if args.arm == "base" and args.prior_json is not None:
        parser.error("--prior-json is only valid when --arm=prior")
    return args


def paper_content(paper: Any) -> str:
    if not isinstance(paper, dict) or not isinstance(paper.get("metadata"), dict):
        raise ValueError("Paper JSON must contain a metadata object.")
    metadata = paper["metadata"]
    missing = [key for key in ("title", "abstractText", "sections") if key not in metadata]
    if missing:
        raise ValueError(f"Paper metadata is missing: {', '.join(missing)}")
    if not isinstance(metadata["sections"], list):
        raise ValueError("Paper metadata sections must be a list.")

    content = ["Title", metadata["title"], "Abstract", metadata["abstractText"]]
    for index, section in enumerate(metadata["sections"]):
        if not isinstance(section, dict) or "heading" not in section or "text" not in section:
            raise ValueError(f"Paper metadata section {index} must contain heading and text.")
        content.extend((section["heading"], section["text"]))
    return "\n".join("N/A" if value is None else str(value) for value in content).encode(
        "utf-8", "ignore"
    ).decode("utf-8").strip()


def question_prompt(content: str, prior: str, prompts: PromptCatalog | None = None) -> str:
    prompts = prompts or load_prompts()
    return prompts.render("reviewer2.question_user", system=prompts.render("reviewer2.system"), content=content, prior_block=prior_block(prior, prompts))


def review_prompt(content: str, questions: str, prompts: PromptCatalog | None = None) -> str:
    prompts = prompts or load_prompts()
    return (
        prompts.render("reviewer2.review_user", system=prompts.render("reviewer2.system"), content=content, questions=questions)
    )


def complete(endpoint: Endpoint, prompt: str) -> tuple[str, dict[str, Any]]:
    started = time.monotonic()
    response = OpenAI(
        base_url=endpoint.base_url.rstrip("/"), api_key=endpoint.api_key()
    ).completions.create(model=endpoint.model, prompt=prompt, **GENERATION)
    usage = response.usage
    call = {
        "endpoint": endpoint.name,
        "model": response.model,
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "elapsed_seconds": time.monotonic() - started,
        "finish_reason": response.choices[0].finish_reason,
    }
    return response.choices[0].text or "", call


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    fingerprint = prompts.fingerprint("reviewer2", "baseline")
    checkpoint = args.output.with_suffix(args.output.suffix + ".questions.json")
    if args.stage != "questions" and args.output.exists() and not args.force:
        check_cached_prompts(read_json(args.output), fingerprint)
        print(args.output)
        return
    if args.stage == "questions" and checkpoint.exists() and not args.force:
        check_cached_prompts(read_json(checkpoint), fingerprint)
        print(checkpoint)
        return

    content = paper_content(read_json(args.paper_json))
    prior = load_prior(args.prior_json)
    endpoints = load_endpoints(args.endpoints)
    required_endpoints = {
        "all": ("reviewer2_prompt", "reviewer2_review"),
        "questions": ("reviewer2_prompt",),
        "review": ("reviewer2_review",),
    }[args.stage]
    missing = [name for name in required_endpoints if name not in endpoints]
    if missing:
        raise ValueError(f"Endpoint configuration is missing: {', '.join(missing)}")
    if "reviewer2_prompt" in required_endpoints and endpoints["reviewer2_prompt"].model != PROMPT_MODEL:
        raise ValueError(f"reviewer2_prompt must use {PROMPT_MODEL}.")
    if "reviewer2_review" in required_endpoints and endpoints["reviewer2_review"].model != REVIEW_MODEL:
        raise ValueError(f"reviewer2_review must use {REVIEW_MODEL}.")

    if args.stage == "review":
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Question checkpoint does not exist: {checkpoint}. Run --stage questions first."
            )
        stage1 = read_json(checkpoint)
        check_cached_prompts(stage1, fingerprint)
        questions = stage1["questions"]
        stage1_prompt = stage1["prompt"]
        stage1_usage = stage1["usage"]
    else:
        stage1_prompt = question_prompt(content, prior, prompts)
        questions, stage1_usage = complete(endpoints["reviewer2_prompt"], stage1_prompt)
        write_json(
            checkpoint,
            {
                "schema_version": 1,
                "prompt_sha256": fingerprint,
                "arm": args.arm,
                "paper_sha256": file_sha256(args.paper_json),
                "questions": questions,
                "prompt": stage1_prompt,
                "usage": stage1_usage,
            },
        )
        if args.stage == "questions":
            print(checkpoint)
            return

    stage2_prompt = review_prompt(content, questions, prompts)
    review, stage2_usage = complete(endpoints["reviewer2_review"], stage2_prompt)

    calls = {
        "question_generation": stage1_usage,
        "review_generation": stage2_usage,
    }
    usage = {
        key: sum(call[key] for call in calls.values())
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "elapsed_seconds")
    }
    usage["calls"] = calls
    provenance: dict[str, Any] = {
        "official_repository": "https://github.com/ZhaolinGao/Reviewer2",
        "official_commit": OFFICIAL_COMMIT,
        "official_models": [PROMPT_MODEL, REVIEW_MODEL],
        "endpoint_config": str(args.endpoints.resolve()),
        "generation": GENERATION,
        "context_window": 32_768,
        "rope_scaling": {"type": "linear", "factor": 8},
    }
    if args.prior_json is not None:
        provenance["prior_path"] = str(args.prior_json.resolve())
        provenance["prior_sha256"] = file_sha256(args.prior_json)

    artifact = run_artifact(
        method="reviewer2",
        arm=args.arm,
        paper_path=args.paper_json,
        review=review,
        usage=usage,
        provenance=provenance,
    )
    artifact["questions"] = questions
    artifact["prompt_sha256"] = fingerprint
    artifact["prompts"] = {
        "question_generation": stage1_prompt,
        "review_generation": stage2_prompt,
    }
    write_json(args.output, artifact)
    print(args.output)


if __name__ == "__main__":
    main()
