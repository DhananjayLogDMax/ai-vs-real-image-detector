
import cv2
import numpy as np
from PIL import Image


def create_heatmap(gradcam_output, original_image):

    width, height = original_image.size

    # Convert Grad-CAM values to 8-bit image.
    heatmap = np.uint8(
        255 * np.clip(gradcam_output, 0, 1)
    )

    # Apply JET color map.
    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # OpenCV uses BGR; convert to RGB.
    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Resize heatmap to original image dimensions.
    colored_heatmap = cv2.resize(
        colored_heatmap,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    heatmap_image = Image.fromarray(colored_heatmap)

    return heatmap_image


def create_overlay(original_image, heatmap_image, alpha=0.40):

    original_image = original_image.convert("RGB")
    heatmap_image = heatmap_image.convert("RGB")

    overlay = Image.blend(
        original_image,
        heatmap_image,
        alpha
    )

    return overlay
