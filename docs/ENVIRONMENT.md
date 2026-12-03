# Runtime environments

| Workflow | Specification |
| --- | --- |
| Generation, evaluation, CPU analysis | Python 3.11+ and root `requirements.txt` |
| Native baseline inference | Python 3.11, PyTorch 2.5.1, CUDA 12.1 in `Baselines/environment-benchmark.yml` |
| OCR for scanned PDFs | Optional Docling installation |

The root requirements declare compatible ranges. Install the selected upstream baseline's own dependencies in its separate environment. Source revisions are in `Baselines/configs/provenance.json`.

`config.yaml` selects the judge provider and model. Provider API-key environment variables override YAML credentials. Native endpoints use `Baselines/configs/endpoints.json`, created from its example file, and `CRITIC_NATIVE_ENDPOINT_API_KEY`.

`CRITIC_ARTIFACT_DIR` controls the external working directory independently of the Python environment and shell directory.
