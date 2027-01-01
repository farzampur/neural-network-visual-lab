import numpy as np
from src.network import MLP
from src.detect_shapes import prepare_crop, detect_shapes

def test_prepare_crop_shape():
    crop = np.full((30, 20), 255, dtype=np.uint8)
    assert prepare_crop(crop).shape == (1, 256)

def test_detector_returns_list():
    model = MLP(input_dim=256, hidden_dim=8, seed=1)
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    assert isinstance(detect_shapes(image, model=model, min_area=20), list)
