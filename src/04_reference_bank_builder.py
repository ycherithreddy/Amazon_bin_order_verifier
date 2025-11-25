# src/04_reference_bank_builder.py

import os
import json
import pickle
from tqdm import tqdm
import torch
import clip
from PIL import Image

from src.config import CATALOG_DIR, MODEL_DIR


class ReferenceBankBuilder:
    def __init__(self, clip_model="ViT-L/14"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ReferenceBank] Loading CLIP model: {clip_model}")
        self.model, self.preprocess = clip.load(clip_model, self.device)

    # ------------------------------------------------------------
    # Helper: embed an image
    # ------------------------------------------------------------
    def embed_image(self, img_path):
        try:
            img = Image.open(img_path).convert("RGB")
        except:
            return None

        with torch.no_grad():
            tensor = self.preprocess(img).unsqueeze(0).to(self.device)
            vec = self.model.encode_image(tensor)
            vec = vec / vec.norm(dim=-1, keepdim=True)
        return vec.cpu()

    # ------------------------------------------------------------
    # Helper: embed text (title)
    # ------------------------------------------------------------
    def embed_text(self, text):
        tokens = clip.tokenize([text]).to(self.device)
        with torch.no_grad():
            vec = self.model.encode_text(tokens)
            vec = vec / vec.norm(dim=-1, keepdim=True)
        return vec.cpu()

    # ------------------------------------------------------------
    # Build reference embeddings for all ASINs
    # ------------------------------------------------------------
    def build(self):
        asin_list = [
            f for f in os.listdir(CATALOG_DIR)
            if os.path.isdir(os.path.join(CATALOG_DIR, f))
        ]

        ref_bank = {}
        title_bank = {}
        asin_index = []

        print(f"[ReferenceBank] Found {len(asin_list)} ASIN folders")

        for asin in tqdm(asin_list):
            asin_dir = os.path.join(CATALOG_DIR, asin)
            images = [
                os.path.join(asin_dir, f)
                for f in os.listdir(asin_dir)
                if f.lower().endswith((".jpg", ".png"))
            ]

            if len(images) == 0:
                continue

            # --- image embeddings ---
            embeds = []
            for img_path in images:
                vec = self.embed_image(img_path)
                if vec is not None:
                    embeds.append(vec)

            if len(embeds) == 0:
                continue

            embeds = torch.cat(embeds, dim=0)
            centroid = embeds.mean(dim=0, keepdim=True)
            centroid = centroid / centroid.norm(dim=-1, keepdim=True)

            # add to bank
            ref_bank[asin] = {
                "image_embeds": embeds,
                "centroid": centroid
            }

            # --- title embedding ---
            # infer title from folder name (normalized earlier)
            title_text = asin  # default if no real title available
            title_bank[asin] = self.embed_text(title_text)

            asin_index.append(asin)

        # --------------------------
        # Save outputs
        # --------------------------
        os.makedirs(MODEL_DIR, exist_ok=True)

        with open(os.path.join(MODEL_DIR, "ref_bank.pkl"), "wb") as f:
            pickle.dump(ref_bank, f)

        with open(os.path.join(MODEL_DIR, "title_bank.pkl"), "wb") as f:
            pickle.dump(title_bank, f)

        with open(os.path.join(MODEL_DIR, "asin_index.json"), "w") as f:
            json.dump(asin_index, f, indent=4)

        print("[ReferenceBank] Saved to models folder.")
        print(f"[ReferenceBank] Total ASINs embedded: {len(ref_bank)}")

        return ref_bank, title_bank, asin_index


# ------------------------------------------------------------
# External helper function
# ------------------------------------------------------------
def build_reference_bank():
    builder = ReferenceBankBuilder()
    return builder.build()
