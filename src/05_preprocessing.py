# src/05_preprocessing.py

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import torch
import clip
from io import BytesIO

from src.config import *


class DynamicPreprocessor:
    """
    Generates multiple enhanced versions of the BIN image
    and selects the one with the highest CLIP-clarity score.
    """

    def __init__(self, model_name="ViT-L/14"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("[Preprocessor] Loading CLIP model", model_name)
        self.model, self.preprocess = clip.load(model_name, self.device)

    # -----------------------------------------------------------
    # Utility: Convert to CV2
    # -----------------------------------------------------------
    def load_cv2(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # -----------------------------------------------------------
    # Enhancement Variants
    # -----------------------------------------------------------
    def enhance_sharpen(self, img):
        kernel = np.array([[0, -1, 0],
                           [-1, 5,-1],
                           [0, -1, 0]])
        return cv2.filter2D(img, -1, kernel)

    def enhance_denoise(self, img):
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

    def enhance_gamma(self, img, gamma):
        table = np.array([
            ((i / 255.0) ** gamma) * 255
            for i in np.arange(256)
        ]).astype("uint8")
        return cv2.LUT(img, table)

    def enhance_clahe(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
        l2 = clahe.apply(l)
        merged = cv2.merge((l2,a,b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    # -----------------------------------------------------------
    # CLIP clarity score
    # -----------------------------------------------------------
    def clip_score(self, pil_img):
        """
        Measures 'clarity' by checking embedding self-consistency.
        Lower variance → clearer → higher score.
        """
        img = pil_img.resize((400, 400))

        crops = []
        w, h = img.size
        for i in range(4):
            x = np.random.randint(0, w//5)
            y = np.random.randint(0, h//5)
            crop = img.crop((x, y, x + int(w*0.8), y + int(h*0.8)))
            crops.append(crop)

        embeds = []
        with torch.no_grad():
            for c in crops:
                t = self.preprocess(c).unsqueeze(0).to(self.device)
                v = self.model.encode_image(t)
                v = v / v.norm(dim=-1, keepdim=True)
                embeds.append(v.cpu().numpy())

        embeds = np.vstack(embeds)
        stability = -np.mean(np.std(embeds, axis=0))  # lower variance → better
        return float(stability)

    # -----------------------------------------------------------
    # Main function: return best enhanced BIN image (PIL)
    # -----------------------------------------------------------
    def preprocess_best(self, image_path):
        img = self.load_cv2(image_path)

        # Generate variants
        variants = {
            "original": img,
            "sharpen": self.enhance_sharpen(img),
            "denoise": self.enhance_denoise(img),
            "gamma_08": self.enhance_gamma(img, 0.8),
            "gamma_12": self.enhance_gamma(img, 1.2),
            "clahe": self.enhance_clahe(img)
        }

        # Evaluate clarity with CLIP
        best_name = None
        best_score = -999
        best_img = None

        for key, arr in variants.items():
            pil_img = Image.fromarray(arr)
            score = self.clip_score(pil_img)

            if score > best_score:
                best_score = score
                best_name = key
                best_img = pil_img

        print(f"[Preprocessor] Best variant: {best_name} (score={best_score:.4f})")

        return best_img, best_name
