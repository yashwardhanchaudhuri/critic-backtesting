# Native Model Endpoint Requirements

The benchmark needs three hosted model processes. The endpoints may share one
FastAPI service, but each request must select one of these exact Hugging Face
models:

- `GitBag/Reviewer2_Mp`
- `GitBag/Reviewer2_Mr`
- `WestlakeNLP/DeepReviewer-14B`

Do not quantize or substitute models unless the response reports the
substitution explicitly. Reviewer2's two models must use their native tokenizer
and resized 32,001-token vocabulary. DeepReviewer must use its native chat
template.

## Authentication and configuration

The client will read:

- Base URL from `CRITIC_NATIVE_ENDPOINT_URL`
- Optional bearer token from `CRITIC_NATIVE_ENDPOINT_API_KEY`

No key should be written into the repository. HTTPS is preferred for a remote
host. A private HTTP URL is acceptable over an SSH tunnel or trusted network.

## Required API

An OpenAI-compatible API is preferred.

### Health and discovery

```http
GET /health
```

Expected status: `200`. The body may be any JSON object.

```http
GET /v1/models
```

The response must list all three model IDs above, or separate base URLs must be
provided for services that expose one model each.

### Raw completion for Reviewer2

```http
POST /v1/completions
Content-Type: application/json
Authorization: Bearer <optional token>
```

Example request:

```json
{
  "model": "GitBag/Reviewer2_Mp",
  "prompt": "[INST] ... [/INST]",
  "temperature": 0.7,
  "top_p": 0.7,
  "max_tokens": 1024,
  "seed": 20260714,
  "extra_body": {
    "top_k": 50,
    "repetition_penalty": 1.13
  }
}
```

The same contract applies to `GitBag/Reviewer2_Mr`. The service must support:

- At least 32,768 total tokens.
- `temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_tokens`, and
  deterministic `seed`.
- A response in standard OpenAI completion form:

```json
{
  "model": "GitBag/Reviewer2_Mp",
  "choices": [{"text": "...", "finish_reason": "stop"}],
  "usage": {
    "prompt_tokens": 100,
    "completion_tokens": 200,
    "total_tokens": 300
  }
}
```

The original Reviewer2 demo generates only 1,024 tokens for each stage. The
benchmark will preserve that default initially and record truncation. If the
native output is consistently truncated, both base and prior arms will be
raised to the same output limit.

### Chat completion for DeepReviewer

```http
POST /v1/chat/completions
Content-Type: application/json
Authorization: Bearer <optional token>
```

Example request:

```json
{
  "model": "WestlakeNLP/DeepReviewer-14B",
  "messages": [
    {"role": "system", "content": "You are an expert academic reviewer..."},
    {"role": "user", "content": "<full paper text>"}
  ],
  "temperature": 0.4,
  "top_p": 0.95,
  "max_tokens": 35000,
  "seed": 20260714
}
```

The service must support:

- The model's native chat template.
- At least 90,000 total tokens, matching the official `DeepReviewer` runtime.
- Up to 35,000 generated tokens.
- Standard OpenAI chat output and `usage`:

```json
{
  "model": "WestlakeNLP/DeepReviewer-14B",
  "choices": [{
    "message": {"role": "assistant", "content": "..."},
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 100,
    "completion_tokens": 200,
    "total_tokens": 300
  }
}
```

The first experiment uses the official **Standard Mode** with four simulated
reviewers and self-verification. It does not require the separate OpenScholar
retrieval service used by Best Mode.

## Operational behavior

Each endpoint must:

- Return a non-2xx response with a JSON error instead of an HTML error page.
- Allow at least two concurrent requests or report its concurrency limit.
- Set a server timeout of at least 20 minutes for long DeepReviewer requests.
- Return the actual model ID, finish reason, and token usage.
- Avoid silently clipping the prompt. If context is too long, return a clear
  `400` error with the accepted context limit.
- Avoid server-side retries that can duplicate generations unless an idempotency
  key is supported.

Useful optional fields are `created`, `system_fingerprint`, queue duration, and
generation latency. The benchmark client measures end-to-end latency itself.

## vLLM reference commands

Reviewer2 models should normally be served one at a time because each stage uses
a different checkpoint:

```bash
vllm serve GitBag/Reviewer2_Mp \
  --served-model-name GitBag/Reviewer2_Mp \
  --max-model-len 32768 \
  --dtype bfloat16
```

```bash
vllm serve GitBag/Reviewer2_Mr \
  --served-model-name GitBag/Reviewer2_Mr \
  --max-model-len 32768 \
  --dtype bfloat16
```

DeepReviewer:

```bash
vllm serve WestlakeNLP/DeepReviewer-14B \
  --served-model-name WestlakeNLP/DeepReviewer-14B \
  --max-model-len 90000 \
  --dtype bfloat16
```

If separate services are used, provide the three base URLs. The benchmark
configuration supports per-model URLs.
