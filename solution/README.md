# Multi-Modal Damage Claim Verification System

## Overview

Verifies damage claims (car, laptop, package) by analyzing submitted images alongside the claim conversation, user history, and evidence requirements. Uses Claude claude-sonnet-4-6 with vision to produce structured outputs for each claim.

## Directory Structure

```
solution/
├── process_claims.py          # Main processing script
├── evaluation/
│   ├── evaluate.py            # Evaluation on sample_claims.csv
│   └── evaluation_report.md  # Generated after running evaluate.py
├── dataset/
│   ├── claims.csv             # Test input
│   ├── sample_claims.csv      # Labeled examples
│   ├── user_history.csv
│   └── evidence_requirements.csv
└── README.md
```

## Setup

No external packages required beyond the standard library and `pandas`.

```bash
pip install pandas
```

The system uses `urllib` to call the Anthropic API — no `anthropic` SDK needed. The API key is injected automatically when running on Claude.ai infrastructure. If running locally, set:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

And add this near the top of `process_claims.py` in the `call_claude` function headers:

```python
"x-api-key": os.environ["ANTHROPIC_API_KEY"],
```

## Usage

### Process test claims

```bash
cd solution/
python process_claims.py \
  --input dataset/claims.csv \
  --output output.csv \
  --dataset-dir dataset \
  --image-base /path/to/images/root
```

`--image-base` is the directory where `images/test/...` paths resolve. Default is `.` (current directory).

### Run evaluation on sample claims

```bash
cd solution/evaluation/
python evaluate.py \
  --sample-csv ../dataset/sample_claims.csv \
  --image-base ..
```

This will:
1. Strip labels from `sample_claims.csv`
2. Run the full pipeline on those rows
3. Compare predictions to gold labels
4. Print accuracy by field and write `evaluation_report.md`

## System Design

### One API call per claim
All images for a claim are sent together in a single multimodal request. This minimizes calls while giving the model full context.

### Prompt structure
Each call includes:
- All images (base64 encoded) labeled with their image IDs
- The claim conversation transcript
- User history (claim counts, flags, summary)
- Relevant evidence requirements filtered by claim_object
- Allowed values for each output field
- Strict JSON output format

### Sanitization
All outputs are validated against allowed value sets before writing. Invalid values fall back to `unknown` or `none`.

### Error handling
- 3 retries with exponential backoff on HTTP 429/529
- Fallback row on unrecoverable errors (pipeline never crashes)
- Missing images are noted in the prompt rather than failing silently

### Rate limiting
- 0.5s sleep between calls (configurable)
- At ~1 call/1.5s: ~40 claims/min, safely under Tier 1 RPM limits
- Vision tokens are the main TPM concern; reduce concurrency if hitting limits

## Output Schema

| Column | Description |
|--------|-------------|
| user_id | Claimant user ID |
| image_paths | Semicolon-separated image paths |
| user_claim | Chat transcript |
| claim_object | car, laptop, or package |
| evidence_standard_met | true/false |
| evidence_standard_met_reason | Why evidence is/isn't sufficient |
| risk_flags | Semicolon-separated risk flags |
| issue_type | Visible damage type |
| object_part | Affected part of the object |
| claim_status | supported / contradicted / not_enough_information |
| claim_status_justification | Image-grounded explanation |
| supporting_image_ids | IDs of images supporting the decision |
| valid_image | true/false — whether images are usable |
| severity | none / low / medium / high / unknown |
