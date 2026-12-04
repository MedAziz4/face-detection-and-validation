# Mask classifier

`mask/app.py` provides the FastAPI inference service and `mask/train.py` trains a
MobileNetV2 classifier. The classifier expects a **face crop**, not a full scene;
the caller should crop detected faces with the shared `crops.face_crop` function.

## Labels and data

- `with_mask` maps to `mask`.
- `without_mask` and `mask_weared_incorrect` map to `no_mask`.
- Use face crops where the nose and mouth area is visible enough to judge the label.
- Keep train, validation, and test images disjoint. Prefer splitting by person; at
  minimum, never let crops from the same original image appear in multiple splits.
- Include varied people, viewpoints, lighting, and mask styles. Check class counts;
  training applies class weights to reduce the effect of imbalance.

The trainer expects:

```text
data/
  train/
    mask/
    no_mask/
  validation/
    mask/
    no_mask/
```

An optional held-out test set uses the same class folders under `test/`.

## Prepare face crops from the detector annotations

The source dataset must be available locally or mounted in Colab. Its root should
contain the paths referenced by the JSON records (for example, `images/...`):

```powershell
python tools/prepare_mask_crops.py `
  --images C:\data\mask-dataset `
  --train-json person1_results\data\train.json `
  --validation-json person1_results\data\val.json `
  --output data\mask\crops
```

If you also have a separate, held-out `test.json`, pass `--test-json <path>`.
This script crops only recognized mask labels and ignores generic face-detection
labels. It rejects missing images, empty classes, and source-image overlap between
the supplied splits.

## Retrain with the Surgical YOLO dataset

For Google Colab, place the
`Surgical dataset.v9-755-images-27-02-2025.yolov8` folder in the root of your
Google Drive My Drive. The notebook mounts Drive and reads YOLO class 5
`Surgical Mask` boxes as `mask` and class 8 `no-facial-gear` boxes as `no_mask`:

```powershell
python tools/prepare_surgical_mask_crops.py `
  --dataset "Surgical dataset.v9-755-images-27-02-2025.yolov8" `
  --output mask_data/surgical_mask_crops
```

The preparation step uses eligible annotations from all three source splits,
then creates fresh 70/15/15 train/validation/test splits grouped by source image.
This keeps crops from the same image together while reserving larger validation
and test sets. Open `colab_mask_retrain.ipynb` in Google Colab to train and
evaluate the MobileNetV2 classifier on GPU and download the resulting `.keras`
model.

## Train and evaluate

Run these commands in the repository or a Colab copy with project dependencies
installed:

```powershell
python mask\train.py --data data\mask\crops --output artifacts\mask\mask_classifier.keras
python mask\evaluate.py --model artifacts\mask\mask_classifier.keras --test data\mask\crops\test --output reports\mask\metrics.json
```

The model's sigmoid output is `P(no_mask)`; a score greater than `0.5` selects
`no_mask`. Evaluation reports test binary cross-entropy loss, per-class
precision, recall, F1, accuracy, and the confusion matrix. Do not report test
metrics unless a held-out `test/` set exists.

## Run the API

Mock mode is the default and does not use a trained model. To load the trained
model and run the real classifier:

```powershell
$env:MASK_MODE = "model"
$env:MASK_MODEL = "artifacts/mask/mask_classifier.keras"
python -m uvicorn mask.app:app --host 0.0.0.0 --port 8002
```

Use `GET /health` to verify the selected mode and `POST /predict` to send a
pre-cropped face image.
