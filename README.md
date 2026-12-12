# Symmetric Source Holdout

For each paper, the evaluator builds a concern inventory from the remaining critiques and scores the held-out critique against it.

## Repository map

- `Method/backtesting/` holds the evaluator and an example input manifest.
- `prompts/` holds the YAML template for the four judge prompts.
- `config.example.yaml` shows the judge settings.

## 1. Set up

Use Python 3.11 or newer. Run the commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp config.example.yaml config.yaml
cp prompts/template.yaml.example prompts/defaults.yaml
```

Set the provider and model in `config.yaml`. Set the corresponding environment variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`). Fill in `prompts/defaults.yaml` or pass your YAML file with `--prompts`. Keep the placeholders in the template and use double braces for literal JSON braces in prompt text.

The inventory prompt should request `{"concerns": [{"id": "C001", "concern": "..."}]}`. The scoring prompt should request `{"rows": [{"id": "C001", "label": "CAUGHT"}]}` with one row per inventory ID and labels `CAUGHT`, `PARTIAL`, or `MISSED`.

## 2. Prepare inputs

```bash
mkdir -p ../holdout-inputs
cp Method/backtesting/example_manifest.json ../holdout-inputs/manifest.json
```

Point each source entry at a `.txt` or `.json` critique file. Paths resolve relative to the manifest. Give each paper a unique ID and the same set of at least two named sources.

## 3. Run

```bash
python Method/backtesting/symmetric_source_holdout.py --manifest ../holdout-inputs/manifest.json --validate-only
python Method/backtesting/symmetric_source_holdout.py --manifest ../holdout-inputs/manifest.json --output-dir ../holdout-output
```

The first command checks the inputs without making API calls. The run writes a JSON file for each paper and held-out source, plus `summary.json`.

Strict coverage counts caught concerns, hit coverage counts caught and partial concerns, and weighted coverage gives partial concerns half credit. Each measure uses the frozen inventory as its denominator. The summary averages paper-level scores.

[Contributors](CONTRIBUTORS.md)
