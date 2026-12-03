# Where a Critic Looks

Issue-level backtesting of LLM paper critique, including abstract-guided inspection planning (AGIP), controlled critics, baseline adapters, and symmetric source-holdout evaluation.

## Repository map

```text
Baselines/adapters/       Reviewer2, MARG, TreeReview, and DeepReview adapters
Baselines/configs/        Endpoint templates and upstream source revisions
Method/AGIP/              Two-pass critic, base critic, and plan ablations
Method/backtesting/       Symmetric source-holdout evaluation
Analysis/                 Sensitivity analysis, overlap analysis, and figures
core/                     Configuration, provider clients, and storage
prompts/                  Prompt catalog template and configuration guide
Datasets/README.md        Input formats and directory layout
docs/ENVIRONMENT.md       Runtime environments
scripts/                  Source and repository checks
tests/                    Protocol and PDF extraction tests
workspace_paths.py        Shared input/output path configuration
```

## 1. Prepare the environment

Use Python 3.11 or newer and run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp config.example.yaml config.yaml
```

Set the judge model in `config.yaml`. Provider credentials can be supplied through `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`; environment variables take precedence. The local configuration file is ignored by Git.

Native baseline inference uses a separate GPU environment:

```bash
conda env create -f Baselines/environment-benchmark.yml
conda activate critic-benchmark
python -m pip install -r requirements.txt
cp Baselines/configs/endpoints.example.json Baselines/configs/endpoints.json
```

Configure endpoints and upstream dependencies using [Baselines/README.md](Baselines/README.md). See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for environment details.

## 2. Configure input and output paths

`CRITIC_ARTIFACT_DIR` selects the working directory for experiment inputs and outputs. Its default is `../research-artifacts/critic-backtesting`, resolved relative to this checkout. An override must point outside the checkout.

```bash
export CRITIC_ARTIFACT_DIR="$(cd .. && pwd)/research-artifacts/critic-backtesting"
```

[Datasets/README.md](Datasets/README.md) describes input formats. Relative paths in prepared baseline manifests resolve against `CRITIC_ARTIFACT_DIR`; absolute paths are accepted. Default outputs use `$CRITIC_ARTIFACT_DIR/Results/generated/`.

```bash
python scripts/verify_code.py
python scripts/check_git_contents.py
python -m unittest discover -s tests -v
```

## 3. Generate method and baseline critiques

Set `PAPER_DIR` to a directory containing `paper.pdf` and `abstract.txt`; optional `metadata.json` supplies the title. Select a model available to your provider:

```bash
PAPER_DIR=/path/to/paper_directory
MODEL=your_model_name
python Method/AGIP/enhanced_two_pass.py "$PAPER_DIR" \
  --provider openai --model "$MODEL" --max-tokens 16000
```

The output JSON contains the first-pass inspection plan, second-pass critique, usage, and timing. Digitally typeset PDFs use PyMuPDF; scanned PDFs require the optional Docling OCR environment.

Supply prompts with `--prompts /path/to/catalog.yaml`, or configure a local `prompts/defaults.yaml` and omit that option. The [catalog template](prompts/template.yaml.example) lists the required entries. Partial overrides are supported when local defaults are present. See the [prompt configuration guide](prompts/README.md) for setup and examples.

Prepare baseline inputs from a persona-ablation manifest:

```bash
python Baselines/prepare_inputs.py \
  --source-manifest /path/to/persona_manifest.json \
  --output-dir "$CRITIC_ARTIFACT_DIR/Datasets/baseline_inputs/pilot_inputs"
```

Inspect a baseline command without running inference, then remove `--dry-run` to execute:

```bash
python Baselines/generate_pilot.py \
  --manifest "$CRITIC_ARTIFACT_DIR/Datasets/baseline_inputs/pilot_manifest.json" \
  --methods reviewer2_gpt54 --arms base --smoke --dry-run \
  --run-id reviewer2_smoke
```

`--smoke` selects one paper from the manifest. `base` and `prior` are separate arms. Native-checkpoint and substituted-backbone adapters are distinct configurations. [Baselines/README.md](Baselines/README.md) lists their setup requirements.

## 4. Evaluate symmetric source holdout

Copy `Method/backtesting/example_manifest.json` outside the checkout and replace its example paths with critique files. Paths are relative to the manifest. Each paper needs the same named sources, with at least two sources and a nonempty critique per source.

Validate the cohort before making judge calls:

```bash
python Method/backtesting/symmetric_source_holdout.py \
  --manifest /path/to/manifest.json --validate-only
```

Run the configured judge:

```bash
python Method/backtesting/symmetric_source_holdout.py \
  --manifest /path/to/manifest.json --config config.yaml \
  --bootstrap-draws 10000
```

For each candidate, the runner removes that source, blinds and deterministically reorders the remaining sources, constructs a frozen concern inventory, and scores the held-out critique. It rejects missing sources, duplicate concern judgments, and inconsistent source sets. Resume checks input and configuration fingerprints; changed inputs require a fresh output directory or `--force`.

`Baselines/evaluate_cross_method.py` implements the separate augmented pooled-inventory evaluation.

## 5. Metrics

| Metric | Numerator | Denominator |
| --- | --- | --- |
| Strict coverage | Caught concerns | All scored inventory concerns |
| Hit coverage | Caught + Partial concerns | All scored inventory concerns |
| Weighted coverage | Caught + 0.5 × Partial concerns | All scored inventory concerns |

Source-holdout summaries average paper-level rates and use a fixed-seed paper bootstrap (seed 27). Coverage is measured against the constructed inventory. Pooled-inventory and held-out-inventory evaluations use different reference sets.

AGIP generation sets temperature zero. The source-holdout judge reads its configuration; the cross-method evaluator sets judge temperature 1.0.

## 6. Analysis and figures

The scripts read matrix JSONs and metric tables from the external working directory:

```bash
python Analysis/figures/analyze_sensitivity_atomization.py
MPLBACKEND=Agg python Analysis/figures/make_all_figures.py
```

The sensitivity JSON and figures are written under `$CRITIC_ARTIFACT_DIR/Results/generated/`. Plotting input formats are in [Datasets/README.md](Datasets/README.md).

## Contributors

See [CONTRIBUTORS.md](CONTRIBUTORS.md).
