# Mask classifier TODO

## Dataset notes

- [ ] Use `mask_data/mask_dataset_prepared/variants/variant_A` for training.
- [ ] Do not compare variant A with B: their corresponding image files are identical, but their subject splits differ.
- [ ] The prepared dataset has 50 subjects, each with one `mask` and one `no_mask` image.
- [ ] Variant A splits by subject: 35 train, 7 validation, 8 test. Keep each subject's two images in the same split.
- [ ] Treat the eight-subject test result as preliminary; it is a small test set.
- [ ] Use the face images only in an environment permitted by consent and data-handling requirements.

## Get code and data into Colab

The notebook clones the code from GitHub, so commit and push the latest mask files before running it. Colab does not need a copy of the whole project. Copy only `mask_data/mask_dataset_prepared` to Google Drive; the notebook mounts Drive and reads variant A from there.

```python
from google.colab import drive
drive.mount("/content/drive")
```

The notebook clones `https://github.com/MedAziz4/face-detection-and-validation.git` into `/content/face-detection-and-validation`. If your repository is private, configure GitHub access in Colab without placing a token directly in the notebook.

Put the prepared dataset at:

```text
/content/drive/MyDrive/mask_data/mask_dataset_prepared/variants/variant_A
```

Training outputs and metrics are saved under `/content/drive/MyDrive/mask_runs/`.

Confirm the code and data paths exist:

```python
from pathlib import Path

data = Path("mask_data/mask_dataset_prepared/variants/variant_A")
assert Path("mask/train.py").exists()
for split in ("train", "validation", "test"):
    print(split, {
        label: len(list((data / split / label).glob("*.jpg")))
        for label in ("mask", "no_mask")
    })
```

Expected counts: train `35/35`, validation `7/7`, test `8/8`.

## Install and test the API contract

Colab normally includes TensorFlow. Install the additional packages and verify TensorFlow/GPU:

```python
%pip install -q fastapi "uvicorn[standard]" python-multipart pillow scikit-learn requests httpx

import tensorflow as tf
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
```

Run the contract tests in mock mode before starting the model server:

```python
%env MASK_MODE=mock
!python -m unittest discover -s tests -p test_mask_contract.py -v
```

These tests verify the HTTP contract and label mapping, not model accuracy.

## Train and evaluate

The model maps `mask` to class 0 and `no_mask` to class 1. Train using variant A:

```python
!python mask/train.py \
  --data mask_data/mask_dataset_prepared/variants/variant_A \
  --output artifacts/mask/mask_classifier.keras \
  --epochs 15 \
  --batch-size 16
```

Evaluate only on the held-out test people:

```python
!python mask/evaluate.py \
  --model artifacts/mask/mask_classifier.keras \
  --test mask_data/mask_dataset_prepared/variants/variant_A/test \
  --output reports/mask/metrics.json
```

Review the report:

```python
import json
print(json.dumps(json.load(open("reports/mask/metrics.json")), indent=2))
```

Report per-class precision, recall and F1, accuracy, and the confusion matrix. Do not treat the small test set as strong evidence of generalization.

## Smoke-test the real API

Start Uvicorn with the trained model and send one test crop from each class:

```python
import os, sys, time, subprocess, requests
from pathlib import Path

root = Path.cwd()
env = os.environ.copy()
env["MASK_MODE"] = "model"
env["MASK_MODEL"] = str(root / "artifacts/mask/mask_classifier.keras")
log_path = Path("/tmp/mask-api.log")
log = open(log_path, "w")
server = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "mask.app:app",
     "--host", "127.0.0.1", "--port", "8004"],
    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
)

try:
    for _ in range(30):
        if server.poll() is not None:
            raise RuntimeError(log_path.read_text())
        try:
            health = requests.get("http://127.0.0.1:8004/health", timeout=2)
            if health.ok:
                break
        except requests.RequestException:
            time.sleep(1)
    print("Health:", health.status_code, health.json())

    for expected in ("mask", "no_mask"):
        crop = next((data / "test" / expected).glob("*.jpg"))
        with crop.open("rb") as image:
            response = requests.post(
                "http://127.0.0.1:8004/predict",
                files={"file": (crop.name, image, "image/jpeg")},
                timeout=30,
            )
        print("Expected:", expected, "Response:", response.status_code, response.json())
finally:
    server.terminate()
    server.wait(timeout=10)
    log.close()
```

The service expects a face crop. A successful HTTP response confirms the endpoint works; compare predictions against the held-out evaluation metrics to judge classifier quality.

## Save the trained model

Download the model from Colab if it will be served locally:

```python
from google.colab import files
files.download("artifacts/mask/mask_classifier.keras")
```

Then set `MASK_MODE=model` and `MASK_MODEL` to that file when launching `mask.app` in the local environment.
