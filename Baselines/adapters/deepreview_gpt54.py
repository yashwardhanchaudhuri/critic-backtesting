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
from deepreview_adapter import (
    build_system_prompt,
    DEFAULT_PROVENANCE,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL = "gpt-5.4"
TEMPERATURE = 0.4
TOP_P = 0.95
SEED = 20260714


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the DeepReviewer Standard Mode prompt scaffold with GPT-5.4."
    )
    add_prompt_argument(parser)
    parser.add_argument("--paper-text", type=Path, required=True)
    parser.add_argument("--arm", choices=("base", "prior"), required=True)
    parser.add_argument("--prior-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=35_000)
    args = parser.parse_args()
    if args.arm == "prior" and args.prior_json is None:
        parser.error("--prior-json is required when --arm=prior")
    if args.arm == "base" and args.prior_json is not None:
        parser.error("--prior-json is only valid when --arm=prior")
    return args


def api_key(config_path: Path) -> str:
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    with config_path.open("r", encoding="utf-8") as handle:
        return (yaml.safe_load(handle) or {}).get("api_keys", {}).get("openai", "")


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    fingerprint = prompts.fingerprint("deepreview", "baseline")
    if args.output.exists() and not args.force:
        check_cached_prompts(read_json(args.output), fingerprint)
        print(args.output)
        return

    key = api_key(args.config)
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY or configure api_keys.openai.")

    paper_text = args.paper_text.read_text(encoding="utf-8")
    prior = load_prior(args.prior_json) if args.arm == "prior" else ""
    system_prompt = build_system_prompt(prior, prompts)
    user_prompt = prompts.render("deepreview.user", paper_text=paper_text)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    started = time.monotonic()
    response = OpenAI(api_key=key).chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_completion_tokens=args.max_tokens,
        seed=SEED,
    )
    elapsed_seconds = time.monotonic() - started
    choice = response.choices[0]
    usage = response.usage
    usage_record: dict[str, Any] = {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "elapsed_seconds": elapsed_seconds,
        "finish_reason": choice.finish_reason,
    }
    source = read_json(DEFAULT_PROVENANCE)["repositories"]["deepreview"]
    provenance: dict[str, Any] = {
        "repository": source["url"],
        "commit": source["commit"],
        "model": MODEL,
        "mode": "Standard Mode",
        "reviewer_count": 4,
        "backbone_substitution": (
            "The native DeepReviewer-14B model is replaced with GPT-5.4; "
            "instructions come from the selected YAML prompt catalog."
        ),
        "prompt_implementation": "Loaded from the selected YAML prompt catalog",
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": SEED,
        "max_tokens": args.max_tokens,
    }
    if args.prior_json is not None:
        provenance["prior_path"] = str(args.prior_json.resolve())
        provenance["prior_sha256"] = file_sha256(args.prior_json)

    artifact = run_artifact(
        method="deepreview_style_gpt54",
        arm=args.arm,
        paper_path=args.paper_text,
        review={"raw_text": choice.message.content or ""},
        usage=usage_record,
        provenance=provenance,
    )
    artifact["prompt_sha256"] = fingerprint
    write_json(args.output, artifact)
    print(args.output)


if __name__ == "__main__":
    main()
