# Baseline adapters

The local harness supports `reviewer2`, `reviewer2_gpt54`, `marg`, `treereview`, `deepreview`, and `deepreview_gpt54`. The GPT-adapted variants use a substituted backbone and should be identified accordingly.

| Upstream system | Recorded source revision | Runtime requirement |
| --- | --- | --- |
| Reviewer2 | `59384074a5bba6c497363b25762a99ce6789d3eb` | Two OpenAI-compatible services for prompt and review models |
| MARG | `e4acd42e3a1c39d993258b5409a332b2c20f433c` | Checkout under `Baselines/vendor/marg-reviewer/` |
| TreeReview | `047327d35f028aceb10835999f2d54ec160f0e9d` | Checkout under `Baselines/vendor/tree-review/`, dependencies, and ranker |
| DeepReview | `8c1b253092f3f41b3efc414fb189004855bb49f8` | OpenAI-compatible service for DeepReviewer |

Repository URLs and licensing annotations are recorded in [configs/provenance.json](configs/provenance.json). Obtain the required repositories at those revisions before using their adapters. External source code, virtual environments, checkpoints, and credentials were not copied into this repository.

These external systems and user-supplied paper inputs are runtime dependencies. The repository supplies the method, baseline adapters, evaluation, analysis, and configuration templates.

`configs/endpoints.example.json` is the endpoint template. Copy it to `configs/endpoints.json` and configure the services. Native services read the token from `CRITIC_NATIVE_ENDPOINT_API_KEY`. Change endpoints to match an actual deployment. Endpoint checks contact the configured local services:

```bash
python Baselines/adapters/check_endpoints.py
```

To prepare a cohort, supply `prepare_inputs.py --source-manifest ... --output-dir ...` with the persona-ablation manifest schema and accessible paths. Prepared manifest paths resolve against `CRITIC_ARTIFACT_DIR`; absolute paths are accepted.

`evaluate_cross_method.py` requires the method/arm files selected by its manifest. It builds an augmented pooled inventory. `Method/backtesting/symmetric_source_holdout.py` implements source holdout.

Default outputs go to `$CRITIC_ARTIFACT_DIR/Results/generated/baselines/`.
