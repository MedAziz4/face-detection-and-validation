# Project TODO

## Status

Mask service, training/evaluation scripts, crop preparation, and the real gateway are implemented. Their Python syntax was checked, but **the project, services, training, and tests have not been run**. Model readiness and end-to-end behavior are not yet verified.

## Remaining work

### 1. Prepare consented datasets

- [ ] Collect labeled `mask` and `no_mask` images; use anonymous, consistent `subject_id` values.
- [ ] Collect labeled `cap` and `no_cap` images for the head-cover classifier.
- [ ] Obtain and document consent; keep biometric and staff images local, and define retention/deletion.
- [ ] Populate `data/mask/raw/labels.csv` from `data/mask/raw/labels_template.csv`.
- [ ] Populate `data/head_cover/raw/labels.csv` using `data/head_cover/raw/labels_template.csv`.
- [ ] Use varied people, lighting, angles, and distances. Avoid putting the same person in multiple data splits.

### 2. Generate and review face crops

- [ ] Use the detector to create the mask and head-cover manifests with face boxes.
- [ ] Prepare mask crops with `tools/prepare_mask_crops.py`.
- [ ] Prepare head-cover variants A and B with `tools/prepare_head_crops.py`.
- [ ] Check the generated split files: each partition must contain both classes and subjects must not cross partitions.
- [ ] Visually inspect representative crops, including masked faces and caps, for incorrect boxes, cut-off items, or bad labels.

### 3. Train and evaluate classifiers

- [ ] Train the mask model with `mask/train.py`; save the `.keras` model under `artifacts/mask/models/`.
- [ ] Evaluate it with `mask/evaluate.py`; record confusion matrix and per-class precision, recall, and F1. Highlight `no_mask` recall and false negatives.
- [ ] Train head-cover variants A and B with `head_cover/train.py`.
- [ ] Compare A and B with `head_cover/evaluate.py`; report both results and select a variant based on the held-out test results.
- [ ] Keep test subjects separate from training and validation. Do not tune thresholds on the test set.

### 4. Enroll and evaluate identity matching

- [ ] Enroll consenting staff using multiple face crops, including masked/capped examples where available.
- [ ] Keep the embedding database local; verify `delete_person` removes a person's entries.
- [ ] Evaluate enrolled people and impostors, including masked/capped conditions; choose the threshold using validation data.
- [ ] Record false accepts, false rejects, and the limitations of the small enrollment set.

### 5. Integrate and validate the full flow

- [ ] Configure the detector, mask, and head-cover services with the intended real models; ensure mock modes are not mistaken for real predictions.
- [ ] Start the real gateway in the team environment and verify `/health` and `/verify`.
- [ ] Validate known compliant, no-mask, no-cap, unknown-identity, no-face, low-confidence, and unavailable-service cases.
- [ ] Confirm failures or uncertain classifier results yield `manual_check`; detector failure must not be reported as `no_face`.
- [ ] Run the existing tests, including `tests/test_mask_contract.py` and `tests/test_gateway.py`, and fix any failures.
- [ ] Save annotated outputs and per-service/end-to-end metrics. Clearly identify which results are mock, stand-in, or model-based.

### 6. Finish presentation and handoff

- [ ] Update slides/report with measured results, dataset/split details, limitations, consent/privacy, and known failure cases.
- [ ] Prepare a clearly labeled backup demo and check service health before presenting.
- [ ] Do not claim clinical readiness or use model outputs as the sole basis for denying access; uncertain cases require human review.
