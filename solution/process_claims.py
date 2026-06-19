#!/usr/bin/env python3
"""
Multi-Modal Evidence Review System
Processes damage claims using images + conversation + user history.
"""

import os
import json
import base64
import time
import csv
import urllib.request
import urllib.error
import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1000
MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds between retries
IMAGE_BASE_DIR = "."  # images/test/... paths are relative to this

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity"
]

ALLOWED = {
    "claim_status": {"supported", "contradicted", "not_enough_information"},
    "issue_type": {
        "dent", "scratch", "crack", "glass_shatter", "broken_part",
        "missing_part", "torn_packaging", "crushed_packaging",
        "water_damage", "stain", "none", "unknown"
    },
    "car_part": {
        "front_bumper", "rear_bumper", "door", "hood", "windshield",
        "side_mirror", "headlight", "taillight", "fender",
        "quarter_panel", "body", "unknown"
    },
    "laptop_part": {
        "screen", "keyboard", "trackpad", "hinge", "lid",
        "corner", "port", "base", "body", "unknown"
    },
    "package_part": {
        "box", "package_corner", "package_side", "seal",
        "label", "contents", "item", "unknown"
    },
    "risk_flags": {
        "none", "blurry_image", "cropped_or_obstructed",
        "low_light_or_glare", "wrong_angle", "wrong_object",
        "wrong_object_part", "damage_not_visible", "claim_mismatch",
        "possible_manipulation", "non_original_image",
        "text_instruction_present", "user_history_risk",
        "manual_review_required"
    },
    "severity": {"none", "low", "medium", "high", "unknown"},
    "valid_image": {"true", "false"},
    "evidence_standard_met": {"true", "false"},
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_image_b64(path: str) -> tuple[str, str]:
    """Load image as base64. Returns (b64_data, media_type) or raises."""
    full = Path(IMAGE_BASE_DIR) / path
    if not full.exists():
        raise FileNotFoundError(f"Image not found: {full}")
    ext = full.suffix.lower()
    media_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp"}
    media_type = media_map.get(ext, "image/jpeg")
    with open(full, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8"), media_type


def call_claude(messages: list, system: str = "") -> str:
    """Call Anthropic API with retry logic."""
    payload = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
    }
    if system:
        payload["system"] = system

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""),
            "anthropic-version": "2023-06-01",
        },
        method="POST"
    )

    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                return "".join(
                    block.get("text", "")
                    for block in data.get("content", [])
                    if block.get("type") == "text"
                )
        except urllib.error.HTTPError as e:
            body_text = e.read().decode("utf-8", errors="replace")
            if e.code == 529 or e.code == 429:
                wait = RETRY_DELAY * (attempt + 1)
                print(f"  Rate limited (HTTP {e.code}), waiting {wait}s...")
                time.sleep(wait)
            else:
                raise RuntimeError(f"API error {e.code}: {body_text}")
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"  Error: {e}, retrying...")
                time.sleep(RETRY_DELAY)
            else:
                raise

    raise RuntimeError("Max retries exceeded")


def build_image_content(image_paths: list[str]) -> list:
    """Build list of image content blocks for the API."""
    blocks = []
    missing = []
    for path in image_paths:
        try:
            b64, mtype = load_image_b64(path)
            blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": mtype, "data": b64}
            })
            # label the image
            img_id = Path(path).stem
            blocks.append({"type": "text", "text": f"[Image ID: {img_id}]"})
        except FileNotFoundError:
            missing.append(path)

    if missing:
        blocks.append({
            "type": "text",
            "text": f"NOTE: The following images could not be loaded: {missing}"
        })
    return blocks, missing


def get_part_options(claim_object: str) -> str:
    obj = claim_object.lower()
    if obj == "car":
        return ", ".join(sorted(ALLOWED["car_part"]))
    elif obj == "laptop":
        return ", ".join(sorted(ALLOWED["laptop_part"]))
    elif obj == "package":
        return ", ".join(sorted(ALLOWED["package_part"]))
    return "unknown"


def sanitize(value: str, allowed_set: set, default: str = "unknown") -> str:
    v = str(value).strip().lower()
    if v in allowed_set:
        return v
    return default


def parse_bool(value: str) -> str:
    v = str(value).strip().lower()
    if v in ("true", "1", "yes"):
        return "true"
    return "false"


def sanitize_risk_flags(flags_str: str) -> str:
    flags = [f.strip().lower() for f in flags_str.split(";") if f.strip()]
    valid = [f for f in flags if f in ALLOWED["risk_flags"]]
    if not valid:
        return "none"
    return ";".join(valid)

# ── Core Analysis ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a damage claim verification specialist. You analyze images and claim conversations to determine whether submitted visual evidence supports, contradicts, or lacks enough information to verify a damage claim.

Your analysis must be grounded in what you can actually see in the images. Do not make assumptions beyond what is visible.

Respond ONLY with a valid JSON object. No markdown, no preamble, no explanation outside the JSON."""


def build_analysis_prompt(row: pd.Series, user_history: dict, evidence_reqs: pd.DataFrame) -> str:
    obj = row["claim_object"].lower()
    part_opts = get_part_options(obj)

    # Relevant evidence requirements
    reqs = evidence_requirements_for(obj, evidence_reqs)

    history_text = "No history found."
    if user_history:
        history_text = (
            f"Past claims: {user_history.get('past_claim_count', 0)}, "
            f"Accepted: {user_history.get('accept_claim', 0)}, "
            f"Rejected: {user_history.get('rejected_claim', 0)}, "
            f"Manual review: {user_history.get('manual_review_claim', 0)}, "
            f"Last 90 days: {user_history.get('last_90_days_claim_count', 0)}, "
            f"Flags: {user_history.get('history_flags', 'none')}, "
            f"Summary: {user_history.get('history_summary', '')}"
        )

    return f"""You are reviewing a damage claim.

CLAIM OBJECT: {row['claim_object']}
USER CONVERSATION:
{row['user_claim']}

USER HISTORY:
{history_text}

EVIDENCE REQUIREMENTS:
{reqs}

ALLOWED OBJECT PARTS for '{obj}': {part_opts}

Review each image carefully (labeled with [Image ID: ...] above each one).

Produce a JSON object with EXACTLY these fields:

{{
  "evidence_standard_met": true or false,
  "evidence_standard_met_reason": "one sentence explaining whether the image set meets minimum requirements",
  "risk_flags": ["flag1", "flag2"] or ["none"],
  "issue_type": "one of: dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown",
  "object_part": "one value from the allowed parts list above",
  "claim_status": "supported, contradicted, or not_enough_information",
  "claim_status_justification": "concise image-grounded explanation mentioning relevant image IDs",
  "supporting_image_ids": ["img_1", "img_2"] or ["none"],
  "valid_image": true or false,
  "severity": "none, low, medium, high, or unknown"
}}

RISK FLAG OPTIONS (use exact strings):
none, blurry_image, cropped_or_obstructed, low_light_or_glare, wrong_angle, wrong_object, wrong_object_part, damage_not_visible, claim_mismatch, possible_manipulation, non_original_image, text_instruction_present, user_history_risk, manual_review_required

RULES:
- evidence_standard_met: true only if images show enough to evaluate the specific claim
- valid_image: false if images are unusable (blurry, wrong object, missing)
- Images are the PRIMARY truth; user_history adds risk context only
- Add user_history_risk and manual_review_required flags if user has elevated risk (multiple rejections, recent high claim frequency, or history_flags != none)
- claim_status=contradicted means images clearly show something different from claimed
- claim_status=not_enough_information means evidence is insufficient to decide
- supporting_image_ids: list image IDs that directly support your claim_status decision; use ["none"] if none
- severity=unknown when claim_status is not_enough_information or image quality is poor
- issue_type=none only when the part is clearly visible and undamaged
"""


def evidence_requirements_for(claim_object: str, evidence_reqs: pd.DataFrame) -> str:
    mask = (evidence_reqs["claim_object"].str.lower() == claim_object) | \
           (evidence_reqs["claim_object"].str.lower() == "all")
    rows = evidence_reqs[mask]
    lines = []
    for _, r in rows.iterrows():
        lines.append(f"- [{r['requirement_id']}] {r['applies_to']}: {r['minimum_image_evidence']}")
    return "\n".join(lines) if lines else "No specific requirements found."


def analyze_claim(row: pd.Series, user_history: dict, evidence_reqs: pd.DataFrame) -> dict:
    """Analyze a single claim row and return output dict."""
    image_paths = [p.strip() for p in str(row["image_paths"]).split(";") if p.strip()]

    # Build content blocks
    image_blocks, missing_images = build_image_content(image_paths)

    # Build the user message
    prompt = build_analysis_prompt(row, user_history, evidence_reqs)
    content = image_blocks + [{"type": "text", "text": prompt}]

    # Call API
    response_text = call_claude(
        messages=[{"role": "user", "content": content}],
        system=SYSTEM_PROMPT
    )

    # Parse JSON
    try:
        # Strip potential markdown fences
        clean = response_text.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        result = json.loads(clean.strip())
    except json.JSONDecodeError as e:
        print(f"  JSON parse error: {e}\n  Raw: {response_text[:300]}")
        result = {}

    # Sanitize and map to output columns
    risk_flags_raw = result.get("risk_flags", ["none"])
    if isinstance(risk_flags_raw, list):
        risk_flags_str = ";".join(str(f).strip().lower() for f in risk_flags_raw)
    else:
        risk_flags_str = str(risk_flags_raw)
    risk_flags_clean = sanitize_risk_flags(risk_flags_str)

    supporting_raw = result.get("supporting_image_ids", ["none"])
    if isinstance(supporting_raw, list):
        supporting_str = ";".join(str(s).strip() for s in supporting_raw if s)
    else:
        supporting_str = str(supporting_raw)
    if not supporting_str or supporting_str.lower() == "none":
        supporting_str = "none"

    obj = row["claim_object"].lower()
    part_allowed = ALLOWED.get(f"{obj}_part", ALLOWED["car_part"])

    return {
        "user_id": row["user_id"],
        "image_paths": row["image_paths"],
        "user_claim": row["user_claim"],
        "claim_object": row["claim_object"],
        "evidence_standard_met": parse_bool(str(result.get("evidence_standard_met", "false"))),
        "evidence_standard_met_reason": str(result.get("evidence_standard_met_reason", "")).strip(),
        "risk_flags": risk_flags_clean,
        "issue_type": sanitize(result.get("issue_type", "unknown"), ALLOWED["issue_type"]),
        "object_part": sanitize(result.get("object_part", "unknown"), part_allowed),
        "claim_status": sanitize(result.get("claim_status", "not_enough_information"), ALLOWED["claim_status"], "not_enough_information"),
        "claim_status_justification": str(result.get("claim_status_justification", "")).strip(),
        "supporting_image_ids": supporting_str,
        "valid_image": parse_bool(str(result.get("valid_image", "false"))),
        "severity": sanitize(result.get("severity", "unknown"), ALLOWED["severity"]),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run(input_csv: str, output_csv: str, dataset_dir: str = "dataset",
        image_base: str = ".", verbose: bool = True):
    global IMAGE_BASE_DIR
    IMAGE_BASE_DIR = image_base

    claims = pd.read_csv(input_csv)
    user_hist_df = pd.read_csv(os.path.join(dataset_dir, "user_history.csv"))
    evidence_reqs = pd.read_csv(os.path.join(dataset_dir, "evidence_requirements.csv"))

    # Build user history lookup
    user_hist = {
        row["user_id"]: row.to_dict()
        for _, row in user_hist_df.iterrows()
    }

    results = []
    total = len(claims)

    for i, (_, row) in enumerate(claims.iterrows()):
        uid = row["user_id"]
        print(f"[{i+1}/{total}] Processing {uid}...")
        history = user_hist.get(uid, {})

        try:
            result = analyze_claim(row, history, evidence_reqs)
            results.append(result)
            if verbose:
                print(f"  → {result['claim_status']} | {result['issue_type']} | {result['object_part']} | severity={result['severity']}")
        except Exception as e:
            print(f"  ERROR: {e}")
            # Fallback row
            results.append({
                "user_id": row["user_id"],
                "image_paths": row["image_paths"],
                "user_claim": row["user_claim"],
                "claim_object": row["claim_object"],
                "evidence_standard_met": "false",
                "evidence_standard_met_reason": f"Processing error: {str(e)[:100]}",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Automated review failed; manual inspection required.",
                "supporting_image_ids": "none",
                "valid_image": "false",
                "severity": "unknown",
            })

        # Small delay to respect rate limits
        time.sleep(0.5)

    out_df = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
    out_df.to_csv(output_csv, index=False)
    print(f"\nDone. Wrote {len(out_df)} rows to {output_csv}")
    return out_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process damage claims")
    parser.add_argument("--input", default="dataset/claims.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--image-base", default=".", help="Base dir for image paths")
    args = parser.parse_args()

    run(args.input, args.output, args.dataset_dir, args.image_base)
