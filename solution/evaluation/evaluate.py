#!/usr/bin/env python3
"""
Evaluation script for the damage claim verification system.
Runs the system on sample_claims.csv (which has labels) and computes metrics.
"""

import os
import sys
import json
import time
import pandas as pd
from pathlib import Path

# Add parent dir to import process_claims
sys.path.insert(0, str(Path(__file__).parent.parent))
from process_claims import run, OUTPUT_COLUMNS

# ── Config ─────────────────────────────────────────────────────────────────────

SAMPLE_CSV = "../dataset/sample_claims.csv"
PRED_CSV = "sample_predictions.csv"
REPORT_MD = "evaluation_report.md"
DATASET_DIR = "../dataset"
IMAGE_BASE = ".."  # images/sample/... are relative to solution root


def score_field(pred: pd.DataFrame, gold: pd.DataFrame, field: str) -> dict:
    """Compute exact match accuracy for a field."""
    p = pred[field].astype(str).str.strip().str.lower()
    g = gold[field].astype(str).str.strip().str.lower()
    correct = (p == g).sum()
    total = len(g)
    return {"correct": int(correct), "total": int(total), "accuracy": round(correct / total, 3)}


def score_risk_flags(pred: pd.DataFrame, gold: pd.DataFrame) -> dict:
    """F1-style scoring for semicolon-separated risk flags."""
    tp = fp = fn = 0
    for p_str, g_str in zip(pred["risk_flags"], gold["risk_flags"]):
        p_set = set(p_str.lower().split(";")) - {"none"}
        g_set = set(g_str.lower().split(";")) - {"none"}
        tp += len(p_set & g_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def run_evaluation(sample_csv: str = SAMPLE_CSV, image_base: str = IMAGE_BASE):
    print("=" * 60)
    print("EVALUATION: Running system on sample_claims.csv")
    print("=" * 60)

    # Load gold labels
    gold = pd.read_csv(sample_csv)

    # Build input-only CSV (strip labels before passing to system)
    input_cols = ["user_id", "image_paths", "user_claim", "claim_object"]
    input_df = gold[input_cols].copy()
    input_csv = "/tmp/sample_input_only.csv"
    input_df.to_csv(input_csv, index=False)

    # Time the run
    t0 = time.time()
    pred_df = run(
        input_csv=input_csv,
        output_csv=PRED_CSV,
        dataset_dir=DATASET_DIR,
        image_base=image_base,
        verbose=True
    )
    elapsed = time.time() - t0

    print(f"\nElapsed: {elapsed:.1f}s for {len(gold)} samples ({elapsed/len(gold):.1f}s/claim)")

    # ── Metrics ──────────────────────────────────────────────────────────────
    key_fields = [
        "claim_status", "issue_type", "object_part",
        "severity", "evidence_standard_met", "valid_image"
    ]

    metrics = {}
    print("\n── Field Accuracy ──")
    for field in key_fields:
        if field in pred_df.columns and field in gold.columns:
            s = score_field(pred_df, gold, field)
            metrics[field] = s
            print(f"  {field:30s}: {s['correct']}/{s['total']} = {s['accuracy']:.1%}")

    print("\n── Risk Flags (F1) ──")
    rf_score = score_risk_flags(pred_df, gold)
    metrics["risk_flags"] = rf_score
    print(f"  Precision: {rf_score['precision']:.3f}  Recall: {rf_score['recall']:.3f}  F1: {rf_score['f1']:.3f}")

    # Confusion matrix for claim_status
    print("\n── Claim Status Confusion ──")
    statuses = ["supported", "contradicted", "not_enough_information"]
    print(f"{'':8s}", end="")
    for s in statuses:
        print(f" {s[:8]:>8s}", end="")
    print(" (predicted →)")
    for gs in statuses:
        print(f"{gs[:8]:8s}", end="")
        gold_mask = gold["claim_status"].str.lower() == gs
        for ps in statuses:
            pred_mask = pred_df["claim_status"].str.lower() == ps
            count = (gold_mask & pred_mask).sum()
            print(f" {count:8d}", end="")
        print()

    # ── Write Report ──────────────────────────────────────────────────────────
    n_sample = len(gold)
    n_test = 44  # from claims.csv
    n_images_sample = sum(
        len(p.split(";")) for p in gold["image_paths"]
    )
    n_images_test_est = int(n_images_sample / n_sample * n_test)

    # Rough token estimates (vision input ~1000 tokens/image, prompt ~800, output ~300)
    tokens_per_claim = 1000 * (n_images_sample // n_sample) + 800 + 300
    total_tokens_sample = tokens_per_claim * n_sample
    total_tokens_test = tokens_per_claim * n_test

    # Sonnet 4 pricing: $3/M input, $15/M output
    input_tok_per = 1000 * (n_images_sample // n_sample) + 800
    output_tok_per = 300
    cost_per_claim = (input_tok_per / 1_000_000 * 3) + (output_tok_per / 1_000_000 * 15)
    total_cost_test = cost_per_claim * n_test

    report = f"""# Evaluation Report

## System Overview
Multi-modal damage claim verification using Claude {"{MODEL}"} with vision.
One API call per claim; images sent as base64 with conversation and structured prompt.

## Sample Evaluation Results (sample_claims.csv, n={n_sample})

### Field Accuracy
| Field | Accuracy | Correct / Total |
|-------|----------|-----------------|
"""
    for field, s in metrics.items():
        if "accuracy" in s:
            report += f"| {field} | {s['accuracy']:.1%} | {s['correct']}/{s['total']} |\n"
        else:
            report += f"| {field} (F1) | {s['f1']:.3f} | P={s['precision']:.3f} R={s['recall']:.3f} |\n"

    report += f"""
### Runtime
- Elapsed: {elapsed:.1f}s for {n_sample} claims
- Per-claim latency: {elapsed/n_sample:.1f}s average

## Operational Analysis

### Model Calls
- Sample set ({n_sample} claims): **{n_sample} API calls** (1 per claim)
- Test set ({n_test} claims): **{n_test} API calls** estimated

### Image Count
- Sample images: ~{n_images_sample} images across {n_sample} claims
- Test images (estimated): ~{n_images_test_est} images across {n_test} claims

### Token Usage (Estimates)
- Per claim: ~{input_tok_per:,} input tokens + ~{output_tok_per} output tokens
- Sample set total: ~{total_tokens_sample:,} tokens
- Test set total: ~{total_tokens_test:,} tokens

Note: Vision images contribute ~1,000–1,600 tokens per image depending on resolution.

### Cost (claude-sonnet-4-6, $3/M input · $15/M output)
- Per claim: ~${cost_per_claim:.4f}
- Full test set ({n_test} claims): **~${total_cost_test:.3f}**

### Latency & Rate Limits
- Observed latency: {elapsed/n_sample:.1f}s/claim (includes 0.5s sleep between calls)
- Anthropic Tier 1 limits: ~50 RPM, ~40K TPM for Sonnet
- At 1 call/claim with 0.5s sleep: ~60 claims/min theoretical; vision tokens may reduce effective TPM
- Recommendation: Use 1.0–2.0s delay if hitting TPM limits; batch to 30 calls/min for safety

### Batching & Retry Strategy
- Sequential processing with 0.5s inter-call sleep
- 3 automatic retries on HTTP 429/529 with exponential backoff
- Fallback row written on unrecoverable errors (prevents pipeline failure)
- No caching implemented (claims are unique); add Redis/file cache for dev reruns

### Unnecessary Call Avoidance
- Evidence requirements are loaded once and injected per prompt (no repeated lookups)
- User history is pre-indexed into a dict before the loop
- No redundant calls for multi-image claims; all images sent in one API call per claim
"""

    with open(REPORT_MD, "w") as f:
        f.write(report.replace("{MODEL}", "claude-sonnet-4-6"))

    print(f"\nReport written to {REPORT_MD}")
    print(f"Predictions written to {PRED_CSV}")
    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-csv", default=SAMPLE_CSV)
    parser.add_argument("--image-base", default=IMAGE_BASE)
    args = parser.parse_args()
    run_evaluation(args.sample_csv, args.image_base)
