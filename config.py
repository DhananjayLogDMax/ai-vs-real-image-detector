
# Hugging Face configuration
REPO_ID = "bsgcasa/ai-vs-real-image-detector"
CHECKPOINT_NAME = "checkpoint_full.pth"

# Project configuration
PROJECT_NAME = "AI Real Image Detector"
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

# Expected model configuration
EXPECTED_IMAGE_SIZE = 224
EXPECTED_CLASSES = ["ai_generated", "real"]

# Grad-CAM configuration
GRADCAM_TARGET_LAYER = "features.8"

# Visualization configuration
HEATMAP_ALPHA = 0.40
