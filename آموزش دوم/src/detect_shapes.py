from pathlib import Path
import cv2
import numpy as np
from .network import MLP

def load_model(path="outputs/models/shapes_mlp.npz"):
    data = np.load(path)
    model = MLP(input_dim=256, hidden_dim=data["W1"].shape[1])
    for key in ("W1", "b1", "W2", "b2"):
        setattr(model, key, data[key])
    return model

def _border_is_bright(gray):
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return float(np.median(border)) > 127

def prepare_crop(gray_crop, size=16):
    h, w = gray_crop.shape[:2]
    side = max(h, w) + max(4, int(max(h, w) * .18))
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0, x0 = (side-h)//2, (side-w)//2
    canvas[y0:y0+h, x0:x0+w] = gray_crop
    resized = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32).reshape(1, -1) / 255.0

def detect_shapes(image_bgr, model=None, min_area=450):
    """Find external objects in a phone photo and classify each crop."""
    if model is None:
        model = load_model()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mode = cv2.THRESH_BINARY_INV if _border_is_bright(gray) else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 8 or h < 8:
            continue
        crop = gray[y:y+h, x:x+w]
        # Make the foreground white and background black, matching training inputs.
        if _border_is_bright(gray):
            _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        probability = float(model.predict_proba(prepare_crop(binary))[0])
        results.append({"box": (x, y, w, h), "label": "Circle" if probability >= .5 else "Square",
                        "confidence": probability if probability >= .5 else 1-probability,
                        "circle_probability": probability, "area": float(area)})
    return sorted(results, key=lambda item: item["box"][0])

def annotate_image(image_bgr, detections):
    output = image_bgr.copy()
    for item in detections:
        x, y, w, h = item["box"]
        label = f'{item["label"]} {item["confidence"]:.0%}'
        cv2.rectangle(output, (x, y), (x+w, y+h), (40, 190, 60), 3)
        cv2.putText(output, label, (x, max(24, y-8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, (20, 90, 20), 2, cv2.LINE_AA)
    return output
