import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
)


MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


class MonocularDepthEstimator:
    def __init__(self, num_threads=2):
        # Keep inference conservative on this laptop.
        torch.set_num_threads(num_threads)
        self.device = torch.device("cpu")

        print(f"Loading pretrained model: {MODEL_ID}")
        print("Device: CPU")

        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            MODEL_ID
        ).to(self.device)

        self.model.eval()
        print("Model loaded successfully.")

    @torch.inference_mode()
    def predict(self, image):
        """
        Predict relative depth for a PIL RGB image.

        Returns:
            A float32 NumPy array with the same height and width
            as the input image. Values are relative, not meters.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        outputs = self.model(**inputs)
        predicted_depth = outputs.predicted_depth

        # Model output is usually lower resolution than the input.
        predicted_depth = F.interpolate(
            predicted_depth.unsqueeze(1),
            size=(image.height, image.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze(1)

        depth = predicted_depth[0].cpu().numpy().astype(np.float32)

        if not np.isfinite(depth).all():
            raise ValueError("Model produced non-finite depth values.")

        if float(depth.max() - depth.min()) < 1e-8:
            raise ValueError("Model produced a constant depth map.")

        return depth