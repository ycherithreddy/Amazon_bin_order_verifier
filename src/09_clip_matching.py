# src/09_clip_matching.py
"""
Module 09 — CLIP Matching

Responsibilities
- Load reference banks (image and title) produced by Module 04
- Embed candidate crops (batched) with CLIP
- Compute image-to-image similarity (per-reference votes + centroid sim)
- Compute image-to-text similarity (CLIP text bank)
- Fuse signals into a final confidence score per ASIN
- Return top-N ASIN candidates plus per-ASIN stats for downstream logic

Paths and directories come from src.config
"""

import os
import pickle
import math
import torch
import clip
import numpy as np
from tqdm import tqdm
from PIL import Image

from src.config import MODEL_DIR

# ---------------------
# Hyperparameters
# ---------------------
CLIP_MODEL_NAME = "ViT-L/14"
BATCH_SIZE = 64                # tune depending on GPU memory
VOTE_THRESHOLD = 0.30          # cosine threshold to count a reference "vote"
MIN_VOTES_TO_ACCEPT = 1        # minimal votes to consider acceptance
ALPHA_VOTE = 0.5               # weight for vote fraction
BETA_CENTROID = 0.3            # weight for centroid similarity
GAMMA_TEXT = 0.2               # weight for text similarity
TOP_K = 3                      # return top-k ASINs per crop

# ---------------------
# Helpers: load banks
# ---------------------
def load_ref_banks(model_dir=MODEL_DIR):
    ref_bank_path = os.path.join(model_dir, "ref_bank.pkl")
    title_bank_path = os.path.join(model_dir, "title_bank.pkl")
    asin_index_path = os.path.join(model_dir, "asin_index.json")

    if not os.path.exists(ref_bank_path) or not os.path.exists(title_bank_path):
        raise FileNotFoundError("Reference banks not found. Run Module 04 first.")

    with open(ref_bank_path, "rb") as f:
        ref_bank = pickle.load(f)

    with open(title_bank_path, "rb") as f:
        title_bank = pickle.load(f)

    return ref_bank, title_bank

# ---------------------
# CLIP model loader (cached)
# ---------------------
_clip_model = None
_preprocess = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

def get_clip_model(model_name=CLIP_MODEL_NAME):
    global _clip_model, _preprocess, _device
    if _clip_model is None:
        _clip_model, _preprocess = clip.load(model_name, device=_device)
        _clip_model.eval()
    return _clip_model, _preprocess, _device

# ---------------------
# Embedding helpers
# ---------------------
def embed_crops(crop_pil_list, batch_size=BATCH_SIZE):
    """
    crop_pil_list: list of PIL.Image
    returns: tensor of shape (N, D) on CPU (float32)
    """
    model, preprocess, device = get_clip_model()
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(crop_pil_list), batch_size):
            batch = crop_pil_list[i:i+batch_size]
            toks = torch.cat([preprocess(im).unsqueeze(0) for im in batch], dim=0).to(device)
            vec = model.encode_image(toks)
            vec = vec / vec.norm(dim=-1, keepdim=True)
            embeddings.append(vec.cpu())
    if len(embeddings) == 0:
        return torch.empty((0, model.visual.output_dim), dtype=torch.float32)
    return torch.cat(embeddings, dim=0)

def embed_texts(text_list):
    model, _, device = get_clip_model()
    with torch.no_grad():
        toks = clip.tokenize(text_list).to(device)
        vec = model.encode_text(toks)
        vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.cpu()

# ---------------------
# Match logic
# ---------------------
def compute_similarity_matrix(img_embs, bank_vecs):
    """
    img_embs: (N, D) torch tensor CPU
    bank_vecs: (M, D) torch tensor CPU
    returns: (N, M) numpy array of cosine similarities
    """
    if img_embs.shape[0] == 0 or bank_vecs.shape[0] == 0:
        return np.zeros((img_embs.shape[0], bank_vecs.shape[0]), dtype=np.float32)
    # move to float32 numpy
    A = img_embs.numpy().astype(np.float32)
    B = bank_vecs.numpy().astype(np.float32)
    return np.matmul(A, B.T)

def prepare_ref_matrix(ref_bank):
    """
    Build:
      - all_refs: concatenated reference vectors (M x D)
      - ref_meta: list of tuples (asin, index_in_that_asin)
      - asin_to_slices: mapping asin -> slice indices in all_refs
    """
    asin_to_slices = {}
    ref_list = []
    ref_meta = []

    idx = 0
    for asin, v in ref_bank.items():
        # v["image_embeds"] is a torch tensor (N_ref, D)
        vecs = v["image_embeds"].detach().cpu()
        n = vecs.shape[0]
        if n == 0:
            continue
        ref_list.append(vecs)
        ref_meta.extend([asin] * n)
        asin_to_slices[asin] = (idx, idx + n)
        idx += n

    if len(ref_list) == 0:
        all_refs = torch.empty((0, _clip_model.visual.output_dim))
    else:
        all_refs = torch.cat(ref_list, dim=0)

    return all_refs, ref_meta, asin_to_slices

# ---------------------
# Public API: match crops to ASINs
# ---------------------
def match_crops_to_asins(crop_pil_list, top_k=TOP_K,
                         vote_thr=VOTE_THRESHOLD,
                         alpha=ALPHA_VOTE, beta=BETA_CENTROID, gamma=GAMMA_TEXT):
    """
    Inputs:
      - crop_pil_list: list of PIL.Image crops (from ProposalMerger)
      Returns:
      - list of match-results (one per crop):
        [
          {
            "candidates": [
                {"asin": "...", "votes": int, "vote_frac": float,
                 "centroid_sim": float, "text_sim": float, "final_score": float}
             ],
            "best_asin": "...",
            "accepted": True/False
          },
          ...
        ]
    """
    # load banks
    ref_bank, title_bank = load_ref_banks()
    model, _, _ = get_clip_model()

    # prepare global ref matrix
    all_refs, ref_meta, asin_slices = prepare_ref_matrix(ref_bank)  # all_refs: (M,D)
    # build centroid matrix for asins (asin -> centroid tensor CPU)
    asin_centroids = {}
    for asin, info in ref_bank.items():
        centroid = info.get("centroid")  # torch tensor (1,D)
        if centroid is not None:
            asin_centroids[asin] = centroid.detach().cpu()
        else:
            # fallback compute centroid
            emb = info["image_embeds"].detach().cpu()
            cent = emb.mean(dim=0, keepdim=True)
            cent = cent / cent.norm(dim=-1, keepdim=True)
            asin_centroids[asin] = cent

    # flatten title bank to numpy mapping
    asin_titles = list(title_bank.keys())
    title_vecs = torch.cat([title_bank[a] for a in asin_titles], dim=0) if len(title_bank)>0 else torch.empty((0, model.visual.output_dim))
    # embed crops
    img_embs = embed_crops(crop_pil_list)  # (N, D)

    results = []

    # If there are no reference image vectors, fallback to text-only
    use_image_refs = all_refs.shape[0] > 0

    # compute image->ref similarities if possible
    if use_image_refs and img_embs.shape[0] > 0:
        sim_img_ref = compute_similarity_matrix(img_embs, all_refs)  # (N, M)
    else:
        sim_img_ref = None

    # compute image->centroid similarities (per ASIN)
    # build centroid matrix
    centroid_asins = list(asin_centroids.keys())
    centroid_mat = torch.cat([asin_centroids[a] for a in centroid_asins], dim=0) if len(asin_centroids)>0 else torch.empty((0, model.visual.output_dim))
    sim_img_centroid = None
    if img_embs.shape[0] > 0 and centroid_mat.shape[0] > 0:
        sim_img_centroid = compute_similarity_matrix(img_embs, centroid_mat)  # (N, A)

    # compute image->text similarities
    sim_img_text = None
    if img_embs.shape[0] > 0 and title_vecs.shape[0] > 0:
        # ensure title_vecs is same order as asin_titles
        sim_img_text = compute_similarity_matrix(img_embs, title_vecs)  # (N, T)

    for i in range(img_embs.shape[0]):
        cand_scores = {}

        # 1) image-to-image votes
        if sim_img_ref is not None:
            sims = sim_img_ref[i]  # (M,)
            # count votes per ASIN
            for j, sim_val in enumerate(sims):
                if sim_val >= vote_thr:
                    asin = ref_meta[j]
                    cand_scores.setdefault(asin, {"votes": 0, "vote_sum": 0.0})
                    cand_scores[asin]["votes"] += 1
                    cand_scores[asin]["vote_sum"] += float(sim_val)

        # 2) centroid similarity
        if sim_img_centroid is not None:
            sims_cent = sim_img_centroid[i]  # (A,)
            for k, asin in enumerate(centroid_asins):
                cent_sim = float(sims_cent[k])
                entry = cand_scores.setdefault(asin, {"votes": 0, "vote_sum": 0.0})
                entry.setdefault("centroid_sim", cent_sim)
                entry["centroid_sim"] = cent_sim

        # 3) text similarity
        if sim_img_text is not None:
            sims_text = sim_img_text[i]  # (T,)
            # pick best text per ASIN from asin_titles list
            # asin_titles aligned with title_vecs
            for k, asin in enumerate(asin_titles):
                txt_sim = float(sims_text[k])
                entry = cand_scores.setdefault(asin, {"votes": 0, "vote_sum": 0.0})
                entry.setdefault("text_sim", txt_sim)
                entry["text_sim"] = txt_sim

        # 4) finalize per-ASIN stats and compute final fused score
        candidates = []
        for asin, info in cand_scores.items():
            votes = info.get("votes", 0)
            vote_sum = info.get("vote_sum", 0.0)
            vote_frac = 0.0
            if use_image_refs and asin in asin_slices:
                s,e = asin_slices.get(asin, (0,0))
                nrefs = max(1, e - s)
                vote_frac = votes / float(nrefs)

            centroid_sim = float(info.get("centroid_sim", 0.0))
            text_sim = float(info.get("text_sim", 0.0))

            # fused score: weighted sum (normalize components)
            # vote_frac in [0,1], centroid_sim & text_sim in [-1,1] but typically positive
            final_score = alpha_beta_gamma_score(vote_frac, centroid_sim, text_sim, alpha, beta, gamma)

            candidates.append({
                "asin": asin,
                "votes": int(votes),
                "vote_frac": float(vote_frac),
                "centroid_sim": float(centroid_sim),
                "text_sim": float(text_sim),
                "final_score": float(final_score)
            })

        # if no candidates found, optionally return top centroid/text defaults
        if len(candidates) == 0:
            # fallback: propose top-k centroid/text matches
            fallback = []
            # top centroid
            if sim_img_centroid is not None:
                top_idx = np.argsort(-sim_img_centroid[i])[:top_k]
                for idx in top_idx:
                    asin = centroid_asins[idx]
                    fallback.append({
                        "asin": asin,
                        "votes": 0,
                        "vote_frac": 0.0,
                        "centroid_sim": float(sim_img_centroid[i, idx]),
                        "text_sim": float(sim_img_text[i, asin_titles.index(asin)]) if sim_img_text is not None and asin in asin_titles else 0.0,
                        "final_score": alpha_beta_gamma_score(0.0, float(sim_img_centroid[i, idx]), 0.0, alpha, beta, gamma)
                    })
            candidates = fallback

        # sort candidates by final_score
        candidates = sorted(candidates, key=lambda x: -x["final_score"])[:top_k]

        # decide accept/reject
        best = candidates[0]
        accepted = False
        # acceptance rule: either enough votes or centroid/text high
        if best["votes"] >= MIN_VOTES_TO_ACCEPT:
            accepted = True
        elif best["final_score"] > 0.35:
            accepted = True

        results.append({
            "candidates": candidates,
            "best_asin": best["asin"],
            "accepted": accepted
        })

    return results

# ---------------------
# Utility: fused scoring helper
# ---------------------
def alpha_beta_gamma_score(vote_frac, centroid_sim, text_sim, alpha, beta, gamma):
    """
    Normalizes centroid_sim and text_sim from [-1,1] to [0,1] approximately
    then computes weighted sum.
    """
    # clamp
    cs = float(centroid_sim)
    ts = float(text_sim)

    # normalize to 0..1 (assuming CLIP mostly positive here)
    cs_n = (cs + 1.0) / 2.0
    ts_n = (ts + 1.0) / 2.0

    cs_n = max(0.0, min(1.0, cs_n))
    ts_n = max(0.0, min(1.0, ts_n))
    vf = max(0.0, min(1.0, vote_frac))

    return alpha * vf + beta * cs_n + gamma * ts_n

# ---------------------
# Small wrapper to expose defaults but allow tuning
# ---------------------
def match_crops(crop_pil_list, top_k=TOP_K,
                vote_thr=VOTE_THRESHOLD,
                alpha=ALPHA_VOTE, beta=BETA_CENTROID, gamma=GAMMA_TEXT):
    return match_crops_to_asins(crop_pil_list, top_k=top_k, vote_thr=vote_thr, alpha=alpha, beta=beta, gamma=gamma)
