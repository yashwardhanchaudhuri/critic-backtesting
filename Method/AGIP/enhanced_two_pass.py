"""
Method/AGIP/enhanced_two_pass.py
====================================================
Enhanced two-pass critic.

PASS 1 — Abstract-only persona generation
  System : lean "you are a domain expert reading only the abstract"
  User   : abstract.txt content → outputs CRITIC PERSONA only:
             • Subfield
             • Core mechanism claimed
             • Critical assumptions
             • Expert checkpoints (what a specialist probes immediately)
             • Known failure modes in this subfield papers often hide

PASS 2 — Full review with Pass-1 persona injected into system message
  System : persona from Pass 1 + "you are now doing the full review"
  User   : full paper text + structured review prompt → outputs:
             • TECHNICAL SUMMARY (implementation details, experimental setup,
                                  datasets, metrics, compute — cite tables/eqs)
             • STRENGTHS / WEAKNESSES
             • FORENSIC DEEP-DIVE (math & logic, eval gaps, confounds)
             • MISSING EVALUATIONS
             • SHARPEST FLAW
             • ACCEPTANCE RECOMMENDATION
             • PRODUCTIONIZABILITY SCORECARD (with evidence column)
             • POINTERS (8-20 atomic bullets, every bullet cites text)

Run with:
  conda run -n resxiv python Method/AGIP/enhanced_two_pass.py \
      "Datasets/ICLR/data/oral/WebDevJudge Evaluating MLLMs as Critiques for Web Development Quality" \
      --output-dir outputs/enhanced_two_pass
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT
from core.prompts import PromptCatalog, load_prompts, add_prompt_argument

import argparse
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for p in [str(_ROOT), str(_HERE)]:
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_MAX_TOKENS = 16000
DEFAULT_MODEL = "gpt-5.2-2025-12-11"
DEFAULT_PROVIDER = "openai"

# ─────────────────────────────────────────────────────────────────────────────
# PASS 1 PROMPTS  —  abstract only → persona
# ─────────────────────────────────────────────────────────────────────────────



# ─────────────────────────────────────────────────────────────────────────────
# PASS 2 PROMPTS  —  persona in system, full paper in user
# ─────────────────────────────────────────────────────────────────────────────



# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _flatten_paper_json(paper_json: dict[str, Any]) -> str:
    parts: list[str] = []
    for section, text in paper_json.items():
        if section == "_meta":
            continue
        if not isinstance(text, str) or not text.strip():
            continue
        parts.append(f"=== {section.upper()} ===\n{text.strip()}")
    return "\n\n".join(parts)


def _extract_title(paper_json: dict[str, Any]) -> str:
    meta = paper_json.get("_meta", {})
    title = meta.get("title") or meta.get("name") or ""
    if not title:
        for key in paper_json:
            if key != "_meta":
                title = key
                break
    return title or "unknown"


def _load_api_key(provider: str) -> str:
    import yaml
    env_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    key = os.environ.get(env_map.get(provider, ""), "")
    if key:
        return key
    try:
        cfg = yaml.safe_load((_ROOT / "config.yaml").read_text())
        return cfg.get("api_keys", {}).get(provider, "")
    except Exception:
        return ""


def _parse_synthesis(text: str) -> dict[str, Any]:
    sharpest_flaw = ""
    score_line = ""
    tier = ""
    rationale = ""
    notable_eval_numbers = ""

    m = re.search(r"##\s*SHARPEST FLAW.*?\n(.*?)(?=##|\Z)", text, re.DOTALL | re.IGNORECASE)
    if m:
        sharpest_flaw = m.group(1).strip().lstrip("- ").strip()

    m_rec = re.search(r"##\s*ACCEPTANCE RECOMMENDATION.*?\n(.*?)(?=##|\Z)", text, re.DOTALL | re.IGNORECASE)
    if m_rec:
        block = m_rec.group(1)
        sm = re.search(r"\*\*Score[:\*]*\s*([\d./]+)", block, re.IGNORECASE)
        tm = re.search(r"(?:Tier prediction|Decision)[:\*]*\s*([^\n]+)", block, re.IGNORECASE)
        rm = re.search(r"\*\*Reasoning[:\*]*\s*(.*?)(?=\n\*\*|\Z)", block, re.DOTALL | re.IGNORECASE)
        if sm:
            score_line = f"Score: {sm.group(1).strip()}"
        if tm:
            tier = tm.group(1).strip().strip("*- ")
        if rm:
            rationale = rm.group(1).strip()

    m_eval = re.search(r"##\s*NOTABLE EVAL NUMBERS.*?\n(.*?)(?=##|\Z)", text, re.DOTALL | re.IGNORECASE)
    if m_eval:
        notable_eval_numbers = m_eval.group(1).strip()

    return {
        "signal_quality": tier or "see critique",
        "production_viability": score_line or "see critique",
        "top_hidden_limitation": sharpest_flaw or "see SHARPEST FLAW section",
        "falsifying_experiment": "",
        "weakness_sentences": [],
        "executive_summary": text[:2000] + ("…" if len(text) > 2000 else ""),
        "notable_eval_numbers": notable_eval_numbers,
        "recommendation": tier or "see critique",
        "recommendation_rationale": rationale,
    }


def _save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    logger.info("Saved: %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# Core runner
# ─────────────────────────────────────────────────────────────────────────────

def run_enhanced_two_pass(
    paper_json: dict[str, Any],
    abstract: str,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    output_dir: str | Path = ARTIFACT_ROOT / "Results/generated/enhanced_two_pass",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    patterns_markdown_path: str | Path | None = None,
    disable_thinking: bool = False,
    reasoning_effort: str | None = None,
    prompts: PromptCatalog | None = None,
) -> dict[str, Any]:
    from core.llm_provider import LLMProvider

    import hashlib

    prompts = prompts or load_prompts()
    serialised = json.dumps(paper_json, sort_keys=True, ensure_ascii=False)
    paper_hash = hashlib.sha256(serialised.encode()).hexdigest()[:16]

    title = _extract_title(paper_json)
    paper_text = _flatten_paper_json(paper_json)
    output_dir = Path(output_dir)
    api_key = _load_api_key(provider)
    run_ts = datetime.now(timezone.utc).isoformat()

    llm = LLMProvider(
        provider=provider,
        model=model,
        api_key=api_key,
        temperature=0.0,
        max_tokens=max_tokens,
    )

    # ── PASS 1: abstract only → persona ──────────────────────────────────────
    logger.info("PASS 1 (abstract → persona) | hash=%s | model=%s/%s", paper_hash, provider, model)
    p1_user = prompts.render("agip.pass1_user", title=title, abstract=abstract)
    p1_system = prompts.render("agip.pass1_system")
    if disable_thinking:
        p1_system = f"/no_think\n{p1_system}"
    if reasoning_effort:
        p1_system = f"Reasoning: {reasoning_effort}\n{p1_system}"
    t0 = time.time()
    persona_text = llm.complete(
        system=p1_system,
        user=p1_user,
        call_label="enhanced_two_pass_p1",
    )
    pass1_elapsed = round(time.time() - t0, 2)
    pass1_usage = llm.usage_records[-1]
    logger.info("PASS 1 done: %d chars in %.1fs", len(persona_text), pass1_elapsed)

    # ── PASS 2: persona in system + full paper in user ────────────────────────
    logger.info("PASS 2 (full paper review) starting ...")
    p2_system = prompts.render("agip.pass2_system", persona=persona_text)
    if disable_thinking:
        p2_system = f"/no_think\n{p2_system}"
    if reasoning_effort:
        p2_system = f"Reasoning: {reasoning_effort}\n{p2_system}"

    # Optionally inject patterns markdown as a calibration block
    if patterns_markdown_path:
        patterns_text = Path(patterns_markdown_path).read_text(encoding="utf-8").strip()
        patterns_block = (
            prompts.render("agip.patterns", patterns_text=patterns_text)
        )
        logger.info("Patterns markdown injected: %d chars", len(patterns_text))
    else:
        patterns_block = ""

    p2_user = prompts.render("agip.pass2_user", title=title, paper_text=paper_text, patterns_block=patterns_block)
    t1 = time.time()
    review_text = llm.complete(
        system=p2_system,
        user=p2_user,
        call_label="enhanced_two_pass_p2",
    )
    pass2_elapsed = round(time.time() - t1, 2)
    pass2_usage = llm.usage_records[-1]
    total_elapsed = round(time.time() - t0, 2)
    logger.info("PASS 2 done: %d chars in %.1fs | total %.1fs", len(review_text), pass2_elapsed, total_elapsed)

    # ── Assemble result ──────────────────────────────────────────────────────
    result: dict[str, Any] = {
        "meta": {
            "paper_hash": paper_hash,
            "run_timestamp": run_ts,
            "provider": provider,
            "model": model,
            "method": "enhanced_two_pass",
            "prompt_sha256": prompts.fingerprint("agip"),
            "patterns_markdown": str(patterns_markdown_path) if patterns_markdown_path else None,
            "thinking_disabled": disable_thinking,
            "reasoning_effort": reasoning_effort,
        },
        "pass1_persona": {
            "text": persona_text,
            "elapsed_sec": pass1_elapsed,
            "char_count": len(persona_text),
            "usage": pass1_usage,
        },
        "pass2_review": {
            "text": review_text,
            "elapsed_sec": pass2_elapsed,
            "char_count": len(review_text),
            "usage": pass2_usage,
        },
        "total_elapsed_sec": total_elapsed,
        "usage": llm.usage_summary,
        "title": title,
        "synthesis": _parse_synthesis(review_text),
    }

    slug = model.replace("/", "_")
    variant = "enhanced_two_pass_with_patterns" if patterns_markdown_path else "enhanced_two_pass"
    out_path = output_dir / f"{paper_hash}_{provider}_{slug}_{variant}.json"
    _save_json(result, out_path)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    from paper_io import pdf_to_paper_json, resolve_paper_dir

    parser = argparse.ArgumentParser(description="Enhanced two-pass critic")
    add_prompt_argument(parser)
    parser.add_argument("paper_dir", help="Path to ICLR paper directory (contains abstract.txt + paper.pdf)")
    parser.add_argument("--output-dir", default=str(ARTIFACT_ROOT / "Results/generated/enhanced_two_pass"))
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Prefix system prompts with /no_think for models that support it",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high"],
        help="Set gpt-oss-style reasoning effort in system prompts",
    )
    parser.add_argument(
        "--patterns-markdown",
        default=None,
        help="Path to patterns markdown file to inject into Pass 2 (optional)",
    )
    args = parser.parse_args()
    prompts = load_prompts(args.prompts)

    paper_dir = resolve_paper_dir(args.paper_dir)
    logger.info("Paper dir: %s", paper_dir)

    # Read abstract.txt — Pass 1 input
    abstract_path = paper_dir / "abstract.txt"
    if not abstract_path.exists():
        raise FileNotFoundError(f"abstract.txt not found in {paper_dir}")
    abstract = abstract_path.read_text(encoding="utf-8").strip()
    logger.info("Abstract loaded: %d chars", len(abstract))

    # Read title from metadata.json if available, else use folder name
    title = paper_dir.name
    metadata_path = paper_dir / "metadata.json"
    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            title = meta.get("title") or title
        except Exception:
            pass

    # Parse full paper PDF — Pass 2 input
    pdf_path = paper_dir / "paper.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"paper.pdf not found in {paper_dir}")
    paper_json = pdf_to_paper_json(pdf_path, title)
    logger.info("Paper loaded: %d sections", len([k for k in paper_json if k != "_meta"]))

    result = run_enhanced_two_pass(
        paper_json=paper_json,
        abstract=abstract,
        provider=args.provider,
        model=args.model,
        output_dir=args.output_dir,
        max_tokens=args.max_tokens,
        patterns_markdown_path=args.patterns_markdown,
        disable_thinking=args.disable_thinking,
        reasoning_effort=args.reasoning_effort,
        prompts=prompts,
    )

    # Print both passes to terminal
    print("\n" + "═" * 80)
    print("PASS 1 — CRITIC PERSONA (from abstract)")
    print("═" * 80)
    print(result["pass1_persona"]["text"])
    print("\n" + "═" * 80)
    print("PASS 2 — FULL REVIEW")
    print("═" * 80)
    print(result["pass2_review"]["text"])
    print("\n" + "═" * 80)
    print(f"Total elapsed:  {result['total_elapsed_sec']}s")
    print(f"Output saved:   {args.output_dir}/{result['meta']['paper_hash']}_*_enhanced_two_pass.json")


if __name__ == "__main__":
    main()
