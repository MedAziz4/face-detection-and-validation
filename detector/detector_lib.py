"""Compatibility exports for the detector's model, inference, and metrics APIs."""

from detector.geometry import (
    box_giou_xywh,
    box_iou_xywh,
    build_targets,
    iou_one_to_many,
    nms,
)
from detector.inference import detect, load_detector, postprocess, predict_batch, save_checkpoint
from detector.losses import detection_loss, focal_loss, sampled_bce
from detector.metrics import average_precision, match_image, pr_at_threshold
from detector.model import (
    FOCAL_ALPHA,
    FOCAL_GAMMA,
    IMG_SIZE,
    PAD_VALUE,
    STRIDE,
    FaceDetectorNet,
    conv_bn_relu,
    count_params,
    decode_raw,
    letterbox,
    to_tensor,
)
