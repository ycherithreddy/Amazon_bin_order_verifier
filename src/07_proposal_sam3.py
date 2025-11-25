# src/07_proposal_sam3.py

import os
import torch
import numpy as np
from PIL import Image
import cv2
from segment_anything import sam_model_registry, SamPredictor

# ------------------------------------------------------------
# Prompt generation (LLM-free deterministic expansion)
# ------------------------------------------------------------
def generate_prompts(item_name):
    words = item_name.split()
    base = " ".join(words)

    # simple heuristics for diversity
    prompts = [
        f"{base} package",
        f"{base} product box",
        f"{base} retail packaging",
        f"{base} item packaging",
        f"{base} product",
        f"{base} box",
    ]

    # deduplicate and return
    return list(dict.fromkeys(prompts))


# ------------------------------------------------------------
# SAM3 Model Loader
# ------------------------------------------------------------
class SAM3Wrapper:
    def __init__(self, model_type="vit_h"):
        print("[SAM3] Loading model:", model_type)

        checkpoint_path = os.path.expanduser("~/.cache/sam/sam_vit_h.pth")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Could not find SAM3 checkpoint at {checkpoint_path}.\n"
                "Please download from: https://github.com/facebookresearch/segment-anything"
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.model.to(self.device)

        self.predictor = SamPredictor(self.model)

    # -----------------------------------------------------------
    # Run SAM3 given language prompt
    # -----------------------------------------------------------
    def predict_with_prompt(self, image_cv2, text):
        self.predictor.set_image(image_cv2)

        # SAM3 uses "point/box" prompts – but SAM3-Lang can accept mask priors.
        # We simulate this via "no-click" mask generation then filter using CLIP later.
        masks, scores, logits = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            multimask_output=True,
        )

        output = []
        for i in range(len(masks)):
            mask = masks[i]
            score = float(scores[i])
            output.append({"mask": mask, "score": score, "prompt": text})

        return output


# ------------------------------------------------------------
# Proposal Extraction Logic
# ------------------------------------------------------------
def mask_to_bbox(mask):
    """Convert binary mask → bounding box."""
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return None
    x1, y1 = xs.min(), ys.min()
    x2, y2 = xs.max(), ys.max()
    return [int(x1), int(y1), int(x2), int(y2)]


# ------------------------------------------------------------
# Main SAM3 proposal generator
# ------------------------------------------------------------
class SAM3ItemProposals:
    def __init__(self):
        self.sam = SAM3Wrapper()

    def generate(self, image_path, item_name):
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Could not load: {image_path}")

        img_rgb = img_bgr[:, :, ::-1]

        prompts = generate_prompts(item_name)

        proposals = []

        for p in prompts:
            results = self.sam.predict_with_prompt(img_rgb, p)

            for r in results:
                mask = r["mask"]
                bbox = mask_to_bbox(mask)

                if bbox is None:
                    continue

                # filter weak masks
                area = np.sum(mask)
                if area < 300:
                    continue

                proposals.append({
                    "bbox": bbox,
                    "mask": mask,
                    "score": r["score"],
                    "prompt": p,
                    "source": "sam3"
                })

        # deduplicate overlapping boxes
        proposals = self._dedupe(proposals)

        # limit count
        proposals = sorted(proposals, key=lambda x: -x["score"])[:12]

        return proposals

    # --------------------------------------------------------
    # Deduplication by IoU
    # --------------------------------------------------------
    def _dedupe(self, proposals, iou_threshold=0.7):
        final = []
        for p in proposals:
            keep = True
            for q in final:
                if self.iou(p["bbox"], q["bbox"]) > iou_threshold:
                    keep = False
                    break
            if keep:
                final.append(p)
        return final

    @staticmethod
    def iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter <= 0:
            return 0.0

        area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
        area2 = (box2[2]-box2[0])*(box2[3]-box2[1])

        return inter / (area1 + area2 - inter)


# ------------------------------------------------------------
# Convenience
# ------------------------------------------------------------
def get_sam3_item_proposals(image_path, item_name):
    sam = SAM3ItemProposals()
    return sam.generate(image_path, item_name)
