
import torch
import torch.nn.functional as F


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.hook = self.target_layer.register_forward_hook(
            self.save_activation
        )

    def save_activation(self, module, input, output):

        self.activations = output

        output.register_hook(self.save_gradient)

    def save_gradient(self, gradient):

        self.gradients = gradient

    def generate(self, input_tensor, target_class):

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        input_tensor = input_tensor.detach().clone()

        with torch.enable_grad():

            logits = self.model(input_tensor)

            # Select the class whose explanation is required.
            score = logits[0, target_class]

            score.backward()

            gradients = self.gradients
            activations = self.activations

            if gradients is None or activations is None:
                raise RuntimeError("Grad-CAM hooks did not capture data.")

            # Average gradients over spatial dimensions.
            weights = gradients.mean(dim=(2, 3), keepdim=True)

            # Weighted combination of feature maps.
            cam = (weights * activations).sum(dim=1)

            # Keep positive contributions.
            cam = F.relu(cam)

            # Normalize between 0 and 1.
            cam = cam - cam.min()

            cam_max = cam.max()

            if cam_max > 0:
                cam = cam / cam_max

            # Resize to model input resolution.
            cam = F.interpolate(
                cam.unsqueeze(1),
                size=input_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            heatmap = cam.squeeze().detach().cpu().numpy()

        return heatmap

    def remove_hooks(self):

        self.hook.remove()
