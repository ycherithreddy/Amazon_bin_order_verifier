# src/03_catalog_scraper.py

import os
import requests
from PIL import Image, ImageEnhance
from io import BytesIO
import random
from bs4 import BeautifulSoup

from src.config import CATALOG_DIR


# ------------------------------------------------------------
# Helper: ensure ASIN directory
# ------------------------------------------------------------
def ensure_asin_folder(asin):
    asin_dir = os.path.join(CATALOG_DIR, asin)
    os.makedirs(asin_dir, exist_ok=True)
    return asin_dir


# ------------------------------------------------------------
# Helper: download image safely
# ------------------------------------------------------------
def download_image(url, save_path):
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            return False

        img = Image.open(BytesIO(r.content)).convert("RGB")
        img.save(save_path)
        return True
    except:
        return False


# ------------------------------------------------------------
# Amazon scrape fallback (best quality)
# ------------------------------------------------------------
def amazon_scrape(asin, out_dir):
    """
    Attempts to scrape Amazon product gallery images.
    Works if Amazon is not blocking DGX.
    """

    urls = [
        f"https://www.amazon.com/dp/{asin}",
        f"https://www.amazon.in/dp/{asin}",
        f"https://www.amazon.co.uk/dp/{asin}"
    ]

    collected = []

    for url in urls:
        try:
            html = requests.get(url, timeout=8).text
            soup = BeautifulSoup(html, "html.parser")

            imgs = soup.select("img[src]")
            for img_tag in imgs:
                src = img_tag.get("src")
                if "images" in src or "SL" in src or "UL" in src:
                    if src.startswith("http") and src not in collected:
                        collected.append(src)
        except:
            continue

        if len(collected) >= 3:
            break

    # Download top images
    saved = []
    for i, url in enumerate(collected[:3]):
        dst = os.path.join(out_dir, f"amazon_{i}.jpg")
        if download_image(url, dst):
            saved.append(dst)

    return saved


# ------------------------------------------------------------
# Google scrape (HTML parsing method)
# ------------------------------------------------------------
def google_scrape(query, out_dir):
    """
    Uses HTML "tbm=isch" image search.
    Lightweight, no API key required.
    """

    query = query.replace(" ", "+")
    url = f"https://www.google.com/search?tbm=isch&q={query}"

    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        html = requests.get(url, headers=headers, timeout=10).text
        soup = BeautifulSoup(html, "html.parser")
        imgs = soup.find_all("img")

        collected = []
        for img in imgs:
            src = img.get("src")
            if src and src.startswith("http"):
                collected.append(src)
        collected = collected[:5]

        saved = []
        for i, link in enumerate(collected):
            dst = os.path.join(out_dir, f"google_{i}.jpg")
            if download_image(link, dst):
                saved.append(dst)

        return saved

    except:
        return []


# ------------------------------------------------------------
# Bing Scrape (unofficial API)
# ------------------------------------------------------------
def bing_scrape(query, out_dir):
    url = f"https://www.bing.com/images/search?q={query.replace(' ', '+')}"
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        html = requests.get(url, headers=headers, timeout=10).text
        soup = BeautifulSoup(html, "html.parser")
        imgs = soup.find_all("img")

        links = []
        for img in imgs:
            src = img.get("data-src") or img.get("src")
            if src and src.startswith("http"):
                links.append(src)

        links = links[:5]

        saved = []
        for i, link in enumerate(links):
            dst = os.path.join(out_dir, f"bing_{i}.jpg")
            if download_image(link, dst):
                saved.append(dst)

        return saved

    except:
        return []


# ------------------------------------------------------------
# Image augmentation (simple but effective)
# ------------------------------------------------------------
def augment_image(path):
    img = Image.open(path).convert("RGB")

    aug_paths = []

    # brightness variants
    for i, factor in enumerate([0.8, 1.2]):
        dst = path.replace(".jpg", f"_b{i}.jpg")
        ImageEnhance.Brightness(img).enhance(factor).save(dst)
        aug_paths.append(dst)

    # small crop variant
    w, h = img.size
    crop = img.crop((w*0.05, h*0.05, w*0.95, h*0.95))
    dst = path.replace(".jpg", "_crop.jpg")
    crop.save(dst)
    aug_paths.append(dst)

    return aug_paths


# ------------------------------------------------------------
# MASTER FUNCTION
# ------------------------------------------------------------
def get_catalog_images(asin, title):
    """
    Returns list of local file paths of clean images for this ASIN.
    """

    asin_dir = ensure_asin_folder(asin)

    # 1. return cached if exists
    existing = [os.path.join(asin_dir, f) for f in os.listdir(asin_dir) if f.endswith(".jpg")]
    if len(existing) >= 2:
        return existing

    # 2. Amazon attempt
    amazon_imgs = amazon_scrape(asin, asin_dir)

    # 3. Google attempt (fallback)
    if len(amazon_imgs) < 2:
        google_imgs = google_scrape(title, asin_dir)
    else:
        google_imgs = []

    # 4. Bing attempt (last fallback)
    if len(amazon_imgs) + len(google_imgs) < 2:
        bing_imgs = bing_scrape(title, asin_dir)
    else:
        bing_imgs = []

    all_imgs = amazon_imgs + google_imgs + bing_imgs

    # 5. If still too few, return nothing
    if len(all_imgs) == 0:
        return []

    # 6. Augment top image
    if len(all_imgs) >= 1:
        augment_image(all_imgs[0])

    return [os.path.join(asin_dir, f) for f in os.listdir(asin_dir) if f.endswith(".jpg")]
