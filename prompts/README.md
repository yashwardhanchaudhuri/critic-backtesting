# Prompt configuration

Prompt catalogs and overrides are local files excluded by `.gitignore`. The [catalog template](template.yaml.example) lists every supported entry and its required placeholders.

Create a local default catalog, replace each `REPLACE_WITH_YOUR_PROMPT` marker with your instructions, then run without a prompt-file argument:

```bash
cp prompts/template.yaml.example prompts/defaults.yaml
# Edit prompts/defaults.yaml before running generation.
python Method/AGIP/enhanced_two_pass.py /path/to/paper_directory \
  --provider openai --model your_model_name
```

Alternatively, supply a complete YAML catalog at any location:

```bash
python Method/AGIP/enhanced_two_pass.py /path/to/paper_directory \
  --provider openai --model your_model_name \
  --prompts /path/to/catalog.yaml
```

When local defaults are available, `--prompts` also accepts a partial override. For example:

```yaml
agip:
  pass1_system: |
    Build a precise inspection plan using only the supplied abstract.
    Identify technical assumptions and checks relevant to the claimed method.
```

Without local defaults, the supplied file must contain the complete catalog. Missing files, incomplete catalogs, and unfilled example markers cause an error before model calls. Imports, command help, and unit tests work without a local catalog.

## Catalog sections

| Section | Used by |
| --- | --- |
| `agip` | Abstract planning, full-paper critique, and optional pattern calibration |
| `base_critic` | The single-pass critic |
| `ablation` | Neutral, generic, shuffled, and checklist controls |
| `issue_judge` | Issue-matrix construction and pairwise ablation judging |
| `source_holdout` | Blinded inventory construction and held-out scoring |
| `pooled_judge` | Cross-method pooled inventories and scoring |
| `reviewer2` | Native and adapted two-stage Reviewer2 scaffolds |
| `deepreview` | Native and adapted DeepReviewer scaffolds |
| `baseline` | Shared prior-injection instructions |

The generation, ablation, judging, and baseline launchers accept the same `--prompts` option. The baseline orchestrator forwards the file to its workers. MARG and TreeReview retain their upstream prompt configurations; this catalog controls the prior-injection text added by their adapters.

## Template rules

Replace the example markers, keeping each template's named placeholders, such as `{abstract}`, `{persona}`, and `{paper_text}`. Placeholders are filled once with the current run's inputs. Write literal braces as `{{` and `}}`, including JSON examples. Empty strings, null values, duplicate keys, unknown entries, and changed placeholder names are rejected before generation.

Prompt selection is independent of the optional `--patterns-markdown` input. Without that flag, `{patterns_block}` is empty. Omitting `--prompts` uses the local default catalog; it does not remove the method's instructions or stages.

## Python API

Load the same catalog and pass it explicitly to a runner:

```python
from core.prompts import load_prompts
from Method.AGIP.enhanced_two_pass import run_enhanced_two_pass

selected = load_prompts("/path/to/custom.yaml")
result = run_enhanced_two_pass(paper_json, abstract, prompts=selected)
```

Omit `prompts=` to use local defaults. Catalogs are immutable and independent, so concurrent runs can use different prompt files.

Generated records include a fingerprint of their selected prompt templates. Cached runs and checkpoints with different or unrecorded prompt fingerprints require a fresh output directory or regeneration with the runner's force option. A Reviewer2 review-only run needs a question checkpoint generated with matching prompts.
