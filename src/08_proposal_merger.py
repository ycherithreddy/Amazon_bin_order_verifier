# src/08_proposal_merger.py

import cv2
import numpy as np
from PIL import Image

# ------------------------------------------------------------
# Utility: IoU
# ------------------------------------------------------------
def bbox_iou(boxA, boxB):
    x1 = max(boxA[0], boxB[0])
    y1 = max(boxA[1], boxB[1])
    x2 = min(boxA[2], boxB[2])
    y2 = min(boxA[3], boxB[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0

    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    return inter / (areaA + areaB - inter)


# ------------------------------------------------------------
# Clean & Normalize Proposals
# ------------------------------------------------------------
def clean_box(b):
    """Ensure minimal size and clamp values."""
    x1, y1, x2, y2 = map(int, b)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return [x1, y1, x2, y2]


# ------------------------------------------------------------
# Merge proposals together
# ------------------------------------------------------------
class ProposalMerger:
    def __init__(self):
        pass

    def merge(self, image_path, yolo_props, sam_props, max_proposals=20):
        """
        Merges and deduplicates YOLO-world + SAM3 proposals.

        Output: list of unified proposals:
        {
            "bbox": [...],
            "mask": mask,
            "crop": PIL.Image,
            "score": float,
            "source": "sam3" or "yolo_world"
        }
        """

        # Load image for cropping
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Could not load: {image_path}")

        img_rgb = img_bgr[:, :, ::-1]

        # Normalize proposals
        merged = []

        # ------------------------------------------------------------
        # Process YOLO proposals
        # ------------------------------------------------------------
        for p in yolo_props:
            b = clean_box(p["bbox"])
            if not b:
                continue

            merged.append({
                "bbox": b,
                "mask": None,
                "score": p["score"],
                "source": "yolo_world",
                "prompt": None
            })

        # ------------------------------------------------------------
        # Process SAM3 proposals
        # ------------------------------------------------------------
        for p in sam_props:
            b = clean_box(p["bbox"])
            if not b:
                continue

            # SAM3 proposals get a mild score boost
            merged.append({
                "bbox": b,
                "mask": p["mask"],
                "score": p["score"] + 0.05,
                "source": "sam3",
                "prompt": p.get("prompt")
            })

        # ------------------------------------------------------------
        # Sort by score (descending)
        # ------------------------------------------------------------
        merged = sorted(merged, key=lambda x: -x["score"])

        # ------------------------------------------------------------
        # IoU Deduplication
        # ------------------------------------------------------------
        final = []
        for p in merged:
            keep = True
            for q in final:
                if bbox_iou(p["bbox"], q["bbox"]) > 0.65:
                    keep = False
                    break
            if keep:
                final.append(p)
            if len(final) >= max_proposals:
                break

        # ------------------------------------------------------------
        # Crop the proposals (PIL Images)
        # ------------------------------------------------------------
        for p in final:
            x1, y1, x2, y2 = p["bbox"]
            crop = img_rgb[y1:y2, x1:x2]
            crop_pil = Image.fromarray(crop)
            p["crop"] = crop_pil

        return final


# ------------------------------------------------------------
# Convenience function
# ------------------------------------------------------------
def merge_proposals(image_path, yolo_props, sam_props):
    merger = ProposalMerger()
    return merger.merge(image_path, yolo_props, sam_props)
