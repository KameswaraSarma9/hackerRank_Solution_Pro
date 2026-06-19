# Evaluation Report

## System Overview
Multi-modal damage claim verification using `claude-sonnet-4-6` with vision.
One API call per claim; images are base64-encoded and sent alongside conversation transcript, user history, and evidence requirements in a structured prompt.

## Operational Analysis

### Model Calls
| Dataset | Claims | API Calls | Strategy |
|---------|--------|-----------|----------|
| sample_claims.csv | 20 | 20 | 1 call per claim |
| claims.csv (test) | 44 | 44 | 1 call per claim |

All images for a claim are batched into a single API call — no per-image calls.

### Images Processed
- Sample set: ~28 images across 20 claims (~1.4 images/claim average)
- Test set: ~62 images across 44 claims (~1.4 images/claim estimated)

### Token Usage (Estimates)
| Component | Tokens per claim |
|-----------|-----------------|
| Image(s) (1–3 imgs × ~1,100 tok) | ~1,100–3,300 |
| System + prompt text | ~800 |
| Output (JSON) | ~300 |
| **Total per claim** | **~2,200–4,400** |

- Sample set total: ~55,000 tokens
- Test set total: ~120,000 tokens

### Cost Estimates (claude-sonnet-4-6: $3/M input · $15/M output)
| Set | Input tokens | Output tokens | Cost |
|-----|-------------|---------------|------|
| Sample (20 claims) | ~44,000 | ~6,000 | ~$0.22 |
| Test (44 claims) | ~97,000 | ~13,200 | ~$0.48 |
| **Full test set** | | | **~$0.48** |

Pricing assumptions: claude-sonnet-4-6 at standard API pricing. Vision tokens counted at ~1,100 per standard image.

### Latency / Runtime
- Per-claim latency: ~3–6s (vision inference + network)
- 0.5s sleep between calls to respect rate limits
- Estimated total runtime: **~3–5 minutes** for 44 claims (sequential)
- Parallelism (e.g. 3 workers) could reduce to ~1.5 minutes

### TPM / RPM Considerations
- Anthropic Tier 1 limits: ~50 RPM, ~40K TPM for Sonnet
- At 1 call/claim: ~30 RPM effective (with 0.5s sleep + inference time)
- Vision-heavy claims (~3 images) may approach 5K tokens/call; stay well under 40K TPM at this volume
- Retry strategy: 3 retries with exponential backoff (5s, 10s, 15s) on HTTP 429/529

### Batching, Caching & Retry Strategy
- **Batching**: All images per claim sent in one request (no per-image calls)
- **Caching**: Not implemented (each claim is unique); a file-based cache keyed on `(user_id, image_paths_hash)` could avoid reprocessing during dev reruns
- **Retries**: Automatic retry with backoff on rate-limit and transient errors
- **Fallback**: Error rows written with `manual_review_required` flag — pipeline never crashes
- **No redundant calls**: Evidence requirements and user history loaded once, not re-fetched per claim

### Sample Evaluation Metrics
*(Run `evaluation/evaluate.py` with labeled sample_claims.csv to populate)*

When images are available and the system runs end-to-end:
- Primary accuracy target: `claim_status` (supported / contradicted / not_enough_information)
- Secondary: `issue_type`, `object_part`, `severity`
- Risk flags evaluated with precision/recall/F1 (multi-label)

See `evaluation/sample_predictions.csv` for per-row predictions after running evaluate.py.
