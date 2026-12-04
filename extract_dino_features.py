import threading

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None
_model_lock = threading.Lock()

# Tạo transform 1 lần, không tạo lại mỗi lần gọi
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _get_model():
    """Chỉ load model ở lần gọi đầu tiên, các lần sau dùng lại."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
                _model = model.to(_device).eval()
    return _model


def extract_dino_features(image_path):
    """
    Trích xuất đặc trưng của ảnh sử dụng ViT-B/16.
    Nhận đường dẫn (str) hoặc ảnh BGR dạng numpy.ndarray.
    """
    if isinstance(image_path, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image_path, cv2.COLOR_BGR2RGB))
    elif isinstance(image_path, str):
        image = Image.open(image_path).convert("RGB")
    else:
        raise ValueError("Input image_path must be a file path (str) or a numpy.ndarray.")

    tensor = _transform(image).unsqueeze(0).to(_device)

    with torch.inference_mode():
        features = _get_model()(tensor)

    return features.squeeze().cpu().numpy()
