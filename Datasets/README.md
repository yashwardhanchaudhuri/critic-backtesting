# Input layout

Paths below are relative to `CRITIC_ARTIFACT_DIR` (default: `../research-artifacts/critic-backtesting` from the checkout).

| Path | Format |
| --- | --- |
| `Datasets/ICLR/data/<decision>/<paper>/` | `paper.pdf`, `abstract.txt`, optional `metadata.json` with a title |
| `Datasets/baseline_inputs/pilot_manifest.json` | Prepared paper manifest consumed by `Baselines/generate_pilot.py` |
| `Datasets/baseline_inputs/<paper>/` | Plain text, Markdown, Reviewer2 JSON, metadata, and optional prior |
| `Results/frozen/legacy/issue_matrix_pipeline_test/` | Per-paper issue matrices for sensitivity analysis |
| `Results/frozen/legacy/issue_matrix_technical_report/` | Paper-level and issue-level CSVs plus summary metrics |
| `Results/frozen/baselines/` | Cross-method evaluation JSONs and generation records |

Prepared manifest file paths resolve against the external working directory. Absolute paths are accepted. `Baselines/prepare_inputs.py` constructs this format from a persona-ablation manifest.

For source-holdout evaluation, use the schema in `Method/backtesting/example_manifest.json`. Critique paths are relative to that manifest.

The summary figure loader reads `Results/frozen/plot_inputs/common30_panels.json` with this schema:

```text
human_salient_hit_recall: mapping from system label to recall percentage
economics:
  GPT: tokens, seconds
  Claude: tokens, seconds
```

System labels are `AGIP`, `MARG-S`, `GPT`, `Claude`, `TreeReview`, `DeepReview`, and `Reviewer2`. Other panels read evaluation JSON and CSV files directly. Generated files default to `Results/generated/` under the external working directory.
