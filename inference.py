
import torch
from PIL import Image
from torchvision import transforms


def get_transform(checkpoint):

    img_size = checkpoint["img_size"]

    mean = checkpoint["normalize_mean"]
    std = checkpoint["normalize_std"]

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    return transform


def preprocess_image(image, checkpoint):

    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = image.convert("RGB")

    transform = get_transform(checkpoint)

    input_tensor = transform(image).unsqueeze(0)

    return input_tensor, image


def predict_image(model, image, checkpoint, device):

    input_tensor, original_image = preprocess_image(
        image,
        checkpoint
    )

    input_tensor = input_tensor.to(device)

    model.eval()

    with torch.inference_mode():

        logits = model(input_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

    ai_probability = probabilities[0].item()
    real_probability = probabilities[1].item()

    threshold = float(checkpoint["threshold"])

    if real_probability >= threshold:
        prediction = "real"
        confidence = real_probability
    else:
        prediction = "ai_generated"
        confidence = ai_probability

    results = {
        "prediction": prediction,
        "confidence": confidence * 100,
        "ai_probability": ai_probability * 100,
        "real_probability": real_probability * 100,
        "threshold": threshold
    }

    return results, input_tensor, original_image
