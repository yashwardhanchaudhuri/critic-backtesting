"""Historical concern-category rules, extracted without changing their order."""
import re

CATEGORY_PATTERNS: list[tuple[str, str, str]] = [
    (
        "Mechanism & theory validity",
        "Mechanism",
        r"theorem|theory|guarantee|assumption|objective|equation|proof|causal|mechanism|principle|derivation|"
        r"reward|threshold|semantic|probabilistic|validity|identifiability|estimator|misspecified",
    ),
    (
        "Experimental controls & ablations",
        "Controls",
        r"ablation|control|component|isolate|scheduler|variant|alternative|baseline.*same|matched|sensitivity|"
        r"hyperparameter|epoch|budget|simpler|paired pseudo|pseudo-comparison",
    ),
    (
        "Comparison fairness & resources",
        "Fairness",
        r"baseline|fair|compute|runtime|resource|tuning|budget|data volume|unpaired.*data|extra data|comparison|"
        r"matched|SSRM|SPA|DPO|SimPO|ORPO|KTO",
    ),
    (
        "Evaluation scope & generalization",
        "Scope",
        r"generalization|out-of-domain|domain|distribution shift|scope|benchmark|evaluation|dataset|setting|"
        r"population|transfer|scaling|saturation|full supervision|100%|higher labeled|nU|n_L|external",
    ),
    (
        "Statistical reliability",
        "Statistics",
        r"statistical|confidence|significance|seed|variance|standard deviation|replication|sample size|small|"
        r"noise|robustness|fragile|bandwidth|KDE|EMA",
    ),
    (
        "Data integrity & leakage",
        "Data integrity",
        r"leakage|overlap|contamination|near-duplicate|similarity|source|selection bias|annotation|license|"
        r"usage restriction|availability|artifact|dataset license",
    ),
    (
        "Human alignment, safety & domain validity",
        "Alignment",
        r"human alignment|human values|safety|harmless|factual|red-team|domain expert|medical|business|"
        r"expert|preference|human evaluation|LLM judge|GPT-judge|judge bias|verbosity|style",
    ),
    (
        "Failure modes & edge cases",
        "Failure modes",
        r"failure mode|edge case|generic|conservative|style imitation|verbosity|case stud|toy|contradict|"
        r"adversarial|low-quality|harmful|mismatched",
    ),
    (
        "Presentation & clarity",
        "Presentation",
        r"presentation|clarity|writing|typo|definition|metric definition|figure|table|overclaim|claim.*exceed|"
        r"readability|explain",
    ),
    (
        "Reproducibility & deployment",
        "Reproducibility",
        r"reproducib|code|implementation|deployment|practical|dependency|production|availability|open source",
    ),
]

def clean_category(text: str) -> tuple[str, str]:
    blob = text.lower()
    for category, short, pattern in CATEGORY_PATTERNS:
        if re.search(pattern, blob, flags=re.IGNORECASE):
            return category, short
    return "Other decision-relevant concerns", "Other"
