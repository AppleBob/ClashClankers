import cv2
import requests
import base64
import numpy as np

PROJECT_ID = "clashclankers-cslrr"
MODEL_VERSION = 5
MODEL_ID = f"{PROJECT_ID}/{MODEL_VERSION}"
print(MODEL_ID)

API_URL = "http://localhost:9001/infer/object_detection"
CONFIDENCE = 0.50
IOU_THRESH = 0.5


def detect(pil_image):
    """
    takes a pyautogui screenshot (PIL Image) and returns detections as a dictionary.
    """

    if pil_image is None:
        raise ValueError("Screenshot image is None")

    # Convert PIL Image -> OpenCV (BGR)
    frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    success, img_encoded = cv2.imencode(".jpg", frame)
    if not success:
        raise ValueError("Failed to encode image")

    img_base64 = base64.b64encode(img_encoded).decode("ascii")

    payload = {
        "model_id": MODEL_ID,
        "image": {
            "type": "base64",
            "value": img_base64,
        },
        "confidence": CONFIDENCE,
        "iou_threshold": IOU_THRESH,
    }

    response = requests.post(API_URL, json=payload, timeout=20)

    if response.status_code != 200:
        raise RuntimeError(
            f"Inference failed ({response.status_code}): {response.text}"
        )

    data = response.json()
    preds = data.get("predictions", [])

    detected_objects = []

    for pred in preds:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["width"])
        h = int(pred["height"])

        x1, y1 = x - w // 2, y - h // 2
        x2, y2 = x + w // 2, y + h // 2

        obj = {
            "name": pred["class"],
            "confidence": float(pred.get("confidence", 0)),
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }

        detected_objects.append(obj)

    return converter({
        "model_id": MODEL_ID,
        "num_detections": len(detected_objects),
        "objects": detected_objects,
        "image_width": frame.shape[1],
        "image_height": frame.shape[0],
    })



def converter(detection_dict):
    """
    converts detection output into:
    {
      "my_units": { "Unit Name": (x, y), ... },
      "enemy_units": { "Unit Name": (x, y), ... }
    }
    """

    my_units = {}
    enemy_units = {}

    objects = detection_dict.get("objects", [])

    for obj in objects:
        raw_name = obj.get("name", "")
        x = int(obj.get("x", 0))
        y = int(obj.get("y", 0))

        if not raw_name:
            continue

        # Determine team
        if raw_name.endswith("_Friendly"):
            unit_name = raw_name.replace("_Friendly", "").replace("_", " ")
            my_units[unit_name] = (x, y)
        else:
            unit_name = raw_name.replace("_", " ")
            enemy_units[unit_name] = (x, y)

    return {
        "my_units": my_units,
        "enemy_units": enemy_units
    }
