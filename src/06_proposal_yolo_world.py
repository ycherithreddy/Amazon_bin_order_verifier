# src/06_proposal_yolo_world.py

import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

class YOLOWorldProposals:
    """
    Wrapper around YOLO-World (Open-Vocabulary YOLO)
    to generate object proposals for bin images.

    This module is meant to provide *general object proposals*
    (not final identification) and is combined with SAM3 proposals
    in the next module.
    """

    def __init__(self, model_name="yolov8x-world.pt"):
        print("[YOLO-World] Loading model:", model_name)
        self.model = YOLO(model_name)

        # universal prompts that increase proposal recall
        self.prompts = [
            "object",
            "box",
            "package",
            "product packaging",
            "retail package"
        ]

    # -----------------------------------------------------------
    # Filter YOLO proposals
    # -----------------------------------------------------------
    def filter_boxes(self, boxes):
        cleaned = []
        for b in boxes:
            x1, y1, x2, y2 = map(int, b["bbox"])
            w = x2 - x1
            h = y2 - y1

            if w < 30 or h < 30:
                continue
            if w/h > 10 or h/w > 10:
                continue
            if b["score"] < 0.15:
                continue

            cleaned.append(b)

        return cleaned

    # -----------------------------------------------------------
    # Run YOLO-World proposals
    # -----------------------------------------------------------
    def generate(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        rgb = img[:, :, ::-1]

        # Run YOLO-world inference with prompts
        results = self.model.predict(
            source=rgb,
            conf=0.1,            # low confidence for proposal recall
            verbose=False,
            classes=None,
            prompt=self.prompts
        )

        proposals = []

        if len(results) == 0:
            return proposals

        r = results[0]

        if r.boxes is None:
            return proposals

        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            score = float(box.conf[0])

            proposals.append({
                "bbox": [
                    int(xyxy[0]),
                    int(xyxy[1]),
                    int(xyxy[2]),
                    int(xyxy[3])
                ],
                "score": score,
                "source": "yolo_world"
            })

        # Apply filtering
        proposals = self.filter_boxes(proposals)

        # Limit max proposals for performance
        proposals = sorted(proposals, key=lambda x: -x["score"])
        proposals = proposals[:15]

        return proposals


# -----------------------------------------------------------
# Convenience function
# -----------------------------------------------------------
def get_yolo_world_proposals(image_path):
    yw = YOLOWorldProposals()
    return yw.generate(image_path)
