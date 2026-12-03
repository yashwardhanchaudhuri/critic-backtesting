from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

from common import file_sha256, load_prior, read_json, run_artifact, write_json
from common import load_prompts, add_prompt_argument, check_cached_prompts
from reviewer2 import OFFICIAL_COMMIT, paper_content, question_prompt, review_prompt


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL = "gpt-5.4"
GENERATION = {
    "temperature": 0.7,
    "top_p": 0.7,
    "max_completion_tokens": 4096,
    "seed": 20260714,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Reviewer2 two-stage prompt scaffold with a GPT-5.4 backbone."
    )
    add_prompt_argument(parser)
    parser.add_argument("--paper-json", type=Path, required=True)
    parser.add_argument("--arm", choices=("base", "prior"), required=True)
    parser.add_argument("--prior-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.arm == "prior" and args.prior_json is None:
        parser.error("--prior-json is required when --arm=prior")
    if args.arm == "base" and args.prior_json is not None:
        parser.error("--prior-json is only valid when --arm=prior")
    return args


def openai_key(config_path: Path) -> str:
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    with config_path.open("r", encoding="utf-8") as handle:
        return (yaml.safe_load(handle) or {}).get("api_keys", {}).get("openai", "")


def complete(client: OpenAI, prompt: str, label: str) -> tuple[str, dict[str, Any]]:
    started = time.monotonic()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        **GENERATION,
    )
    usage = response.usage
    return response.choices[0].message.content or "", {
        "label": label,
        "model": response.model,
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "elapsed_seconds": time.monotonic() - started,
        "finish_reason": response.choices[0].finish_reason,
    }


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    fingerprint = prompts.fingerprint("reviewer2", "baseline")
    if args.output.exists() and not args.force:
        check_cached_prompts(read_json(args.output), fingerprint)
        print(args.output)
        return

    key = openai_key(args.config)
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY or configure api_keys.openai.")

    content = paper_content(read_json(args.paper_json))
    prior = load_prior(args.prior_json) if args.arm == "prior" else ""
    stage1_prompt = question_prompt(content, prior, prompts)
    client = OpenAI(api_key=key)
    questions, stage1_usage = complete(client, stage1_prompt, "question_generation")
    stage2_prompt = review_prompt(content, questions, prompts)
    review, stage2_usage = complete(client, stage2_prompt, "review_generation")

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
        "methodology": "Reviewer2 two-stage prompt-generation scaffold",
        "official_repository": "https://github.com/ZhaolinGao/Reviewer2",
        "official_commit": OFFICIAL_COMMIT,
        "backbone": MODEL,
        "backbone_substitution": (
            "Both Reviewer2 stages use a common GPT-5.4 backbone; released Reviewer2 "
            "fine-tuned models are not used in this standardized track."
        ),
        "generation": GENERATION,
        "prompt_implementation": "Loaded from the selected YAML prompt catalog",
    }
    if args.prior_json is not None:
        provenance["prior_path"] = str(args.prior_json.resolve())
        provenance["prior_sha256"] = file_sha256(args.prior_json)

    artifact = run_artifact(
        method="reviewer2_style_gpt54",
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
