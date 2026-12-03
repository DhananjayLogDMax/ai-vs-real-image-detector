
import torch
import torch.nn as nn
import numpy as np

from torchvision import models
from huggingface_hub import hf_hub_download

from config import (
    REPO_ID,
    CHECKPOINT_NAME,
    DEVICE,
    EXPECTED_CLASSES,
    EXPECTED_IMAGE_SIZE
)


def load_checkpoint():

    print("Downloading pretrained checkpoint...")

    checkpoint_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=CHECKPOINT_NAME
    )

    print("Checkpoint downloaded:", checkpoint_path)

    # Explicitly allow only the NumPy types required
    # by this checkpoint's metadata.
    safe_objects = [
        np._core.multiarray.scalar,
        np.dtype
    ]

    if hasattr(np, "dtypes") and hasattr(np.dtypes, "Float64DType"):
        safe_objects.append(np.dtypes.Float64DType)

    with torch.serialization.safe_globals(safe_objects):

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

    required_keys = [
        "model_state_dict",
        "class_names",
        "threshold",
        "img_size",
        "normalize_mean",
        "normalize_std"
    ]

    missing = [
        key for key in required_keys
        if key not in checkpoint
    ]

    if missing:
        raise ValueError(f"Missing checkpoint keys: {missing}")

    if checkpoint["class_names"] != EXPECTED_CLASSES:
        raise ValueError("Unexpected class ordering in checkpoint!")

    if checkpoint["img_size"] != EXPECTED_IMAGE_SIZE:
        raise ValueError("Unexpected input image size!")

    print("Checkpoint loaded and metadata verified.")

    return checkpoint


def build_model(checkpoint):

    print("Building EfficientNet-B0...")

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(
            in_features,
            len(checkpoint["class_names"])
        )
    )

    result = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    print("Pretrained weights loaded successfully.")

    print("Missing keys:", result.missing_keys)
    print("Unexpected keys:", result.unexpected_keys)

    model = model.to(DEVICE)
    model.eval()

    print("Model device:", DEVICE)

    return model


def load_model():

    checkpoint = load_checkpoint()

    model = build_model(checkpoint)

    return model, checkpoint, DEVICE
