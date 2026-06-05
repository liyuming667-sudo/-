import os
import cv2
import json
import numpy as np
import onnxruntime as ort
from pathlib import Path

# 自动定位根目录
BASE_DIR = Path(__file__).resolve().parent


def process_image(img_path, session, input_name):
    img = cv2.imread(str(img_path))
    if img is None: return None
    orig_h, orig_w = img.shape[:2]

    # 预处理逻辑保持不变...
    img_resized = cv2.resize(img, (640, 640))
    img_float = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # 推理与掩码提取...
    img_tensor = np.expand_dims(np.transpose((img_float - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225], (2, 0, 1)),
                                axis=0)
    outputs = session.run(None, {input_name: img_tensor})
    lane_mask = (outputs[2][0, 0, :, :] > 0.5).astype(np.uint8) * 255

    contours, _ = cv2.findContours(lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for contour in contours:
        if cv2.contourArea(contour) < 50: continue
        points = [[float(p[0][0] * orig_w / 640.0), float(p[0][1] * orig_h / 640.0)] for p in contour]
        shapes.append({"label": "lane", "points": points, "shape_type": "polygon"})

    return {
        "version": "0.3.3",
        "shapes": shapes,
        "imagePath": img_path.name,
        "imageHeight": orig_h,
        "imageWidth": orig_w
    }


def main():
    # 路径自动关联
    model_path = BASE_DIR / "weights" / "yolop-640-640.onnx"
    image_dir = BASE_DIR / "data" / "lane_dataset"

    if not model_path.exists():
        print(f"❌ 找不到模型: {model_path}")
        return

    session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    for img_path in image_dir.glob("*.jpg"):
        json_path = img_path.with_suffix(".json")
        print(f"⏳ 处理: {img_path.name}")
        data = process_image(img_path, session, input_name)
        if data:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()