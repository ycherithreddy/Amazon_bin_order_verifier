# src/config.py

import os

# ---------------------------------------------------
# BASE PROJECT DIRECTORY
# ---------------------------------------------------
BASE_DIR = "/dgxb_home/muef2235/project"

# ---------------------------------------------------
# DATA DIRECTORIES
# ---------------------------------------------------
SUBSET_IMAGES = os.path.join(BASE_DIR, "data/subset_images")
SUBSET_META   = os.path.join(BASE_DIR, "data/subset_metadata")
CATALOG_DIR   = os.path.join(BASE_DIR, "data/catalog")

# ---------------------------------------------------
# OUTPUT DIRECTORIES
# ---------------------------------------------------
OUTPUT_DIR    = os.path.join(BASE_DIR, "data/outputs")
CROPS_DIR     = os.path.join(OUTPUT_DIR, "crops")
OVERLAYS_DIR  = os.path.join(OUTPUT_DIR, "overlays")
RESULTS_DIR   = os.path.join(OUTPUT_DIR, "results")

# ---------------------------------------------------
# MODEL DIRECTORIES
# ---------------------------------------------------
MODEL_DIR = os.path.join(BASE_DIR, "models")
CLIP_DIR = os.path.join(MODEL_DIR, "clip")
SAM_DIR  = os.path.join(MODEL_DIR, "sam")
YOLO_DIR = os.path.join(MODEL_DIR, "yolo")

# ---------------------------------------------------
# Ensure all folders exist
# ---------------------------------------------------
def ensure_directories():
    dirs = [
        SUBSET_IMAGES, SUBSET_META, CATALOG_DIR,
        OUTPUT_DIR, CROPS_DIR, OVERLAYS_DIR, RESULTS_DIR,
        MODEL_DIR, CLIP_DIR, SAM_DIR, YOLO_DIR
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

# Create all directories immediately on import
ensure_directories()
