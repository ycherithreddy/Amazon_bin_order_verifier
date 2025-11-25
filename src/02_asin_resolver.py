# src/02_asin_resolver.py

import os
import json
import re
from difflib import get_close_matches
import torch
import clip
from tqdm import tqdm

from src.config import SUBSET_META, CLIP_DIR


# ------------------------------------------------------------
# Utility: Normalize text
# ------------------------------------------------------------
def normalize_text(t: str):
    t = t.lower().strip()
    t = re.sub(r"[^a-z0-9\s]+", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


# ------------------------------------------------------------
# Step 1: Load ASIN → product_title mapping
# ------------------------------------------------------------
def load_asin_title_map():
    asin_to_title = {}

    for fname in os.listdir(SUBSET_META):
        if not fname.endswith(".json"):
            continue

        fpath = os.path.join(SUBSET_META, fname)

        try:
            meta = json.load(open(fpath))
        except:
            continue

        items = list(meta.get("BIN_FCSKU_DATA", {}).values())

        for item in items:
            asin = item.get("asin")
            title = item.get("product_title") or item.get("title") or ""

            if asin and title:
                asin_to_title[asin] = normalize_text(title)

    return asin_to_title


# ------------------------------------------------------------
# Step 2: Fuzzy resolution
# ------------------------------------------------------------
def fuzzy_resolve(name, asin_to_title):
    titles = list(asin_to_title.values())
    keys   = list(asin_to_title.keys())

    # closest string using difflib
    matches = get_close_matches(name, titles, n=1, cutoff=0.7)

    if matches:
        best_title = matches[0]
        idx = titles.index(best_title)
        return keys[idx]

    return None


# ------------------------------------------------------------
# Step 3: CLIP text matching (for hard cases)
# ------------------------------------------------------------
class ClipTextResolver:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _ = clip.load("ViT-L/14", self.device)

        # cache vector for each ASIN title
        self.asin_embeds = {}
        self.asin_list = []
        self.title_list = []

    def build_title_bank(self, asin_to_title):
        for asin, title in asin_to_title.items():
            text = clip.tokenize([title]).to(self.device)
            with torch.no_grad():
                v = self.model.encode_text(text)
                v = v / v.norm(dim=-1, keepdim=True)
            self.asin_embeds[asin] = v.cpu()
            self.asin_list.append(asin)
            self.title_list.append(title)

    def resolve(self, query):
        q = clip.tokenize([query]).to(self.device)
        with torch.no_grad():
            qv = self.model.encode_text(q)
            qv = qv / qv.norm(dim=-1, keepdim=True)
            qv = qv.cpu()

        best_asin = None
        best_score = -1

        for asin, tv in self.asin_embeds.items():
            score = float((tv @ qv.T).item())
            if score > best_score:
                best_score = score
                best_asin = asin

        return best_asin, best_score


# ------------------------------------------------------------
# MASTER RESOLVER
# ------------------------------------------------------------
class ASINResolver:
    def __init__(self):
        print("[ASIN-Resolver] Loading ASIN-title mapping...")
        self.asin_to_title = load_asin_title_map()
        print(f"[ASIN-Resolver] Loaded {len(self.asin_to_title)} ASIN entries.")

        print("[ASIN-Resolver] Building CLIP text bank...")
        self.clip_resolver = ClipTextResolver()
        self.clip_resolver.build_title_bank(self.asin_to_title)

    def resolve_one(self, item_name):
        """Resolve a single normalized item name to an ASIN."""

        # 1. exact match on product titles
        for asin, title in self.asin_to_title.items():
            if item_name == title:
                return asin

        # 2. fuzzy match
        fuzzy = fuzzy_resolve(item_name, self.asin_to_title)
        if fuzzy:
            return fuzzy

        # 3. CLIP match
        asin, score = self.clip_resolver.resolve(item_name)
        if score > 0.23:   # safe threshold for text2text CLIP
            return asin

        # 4. if all else fails
        return "UNKNOWN-ASIN"

    def resolve_all(self, ordered_items: dict):
        resolved = {}
        for name, qty in ordered_items.items():
            asin = self.resolve_one(name)
            resolved[asin] = qty
        return resolved


# ------------------------------------------------------------
# Convenience
# ------------------------------------------------------------
def resolve_item_asins(ordered_items):
    resolver = ASINResolver()
    return resolver.resolve_all(ordered_items)
