import os
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from datapreprocessor.datasets import PADataset
from datapreprocessor.config import (
    DINO_MODEL,
    DOMAIN_THRESHOLD,
    PPSS_IMAGES_SUBDIR,
    PPSS_MASKS_SUBDIR,
    RANDOM_STATE,
    TARGET_SAMPLE_SIZE,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MASK_EXTENSIONS = {".png", ".bmp", ".tif", ".tiff"}
MASK_SUFFIXES = ("_label", "_labels", "_mask", "_gt", "_seg", "_parsing")


def _normalise_stem(filename):
    stem = os.path.splitext(os.path.basename(filename))[0].lower()

    for suffix in MASK_SUFFIXES:
        if stem.endswith(suffix):
            return stem[:-len(suffix)]

    return stem


def discover_ppss_pairs(root, images_subdir="", masks_subdir=""):
    image_root = os.path.join(root, images_subdir) if images_subdir else root
    mask_root = os.path.join(root, masks_subdir) if masks_subdir else root

    if not os.path.isdir(image_root) or not os.path.isdir(mask_root):
        raise FileNotFoundError(f"PPSS image or mask directory does not exist: {image_root}, {mask_root}")

    mask_index = {}
    for current, _, filenames in os.walk(mask_root):
        for filename in filenames:
            if os.path.splitext(filename)[1].lower() in MASK_EXTENSIONS:
                path = os.path.join(current, filename)
                relative_parent = os.path.relpath(current, mask_root)
                mask_index.setdefault((relative_parent, _normalise_stem(filename)), []).append(path)
                mask_index.setdefault(("", _normalise_stem(filename)), []).append(path)

    pairs = []
    for current, _, filenames in os.walk(image_root):
        for filename in filenames:
            if os.path.splitext(filename)[1].lower() not in IMAGE_EXTENSIONS:
                continue

            image_path = os.path.join(current, filename)
            relative_parent = os.path.relpath(current, image_root)
            stem = _normalise_stem(filename)
            candidates = mask_index.get((relative_parent, stem), [])

            if not candidates:
                candidates = mask_index.get(("", stem), [])

            candidates = [path for path in dict.fromkeys(candidates) if path != image_path]
            if len(candidates) == 1:
                pairs.append((image_path, candidates[0]))

    if not pairs:
        raise ValueError(
            "Could not pair PPSS images with masks. Set PPSS_IMAGES_SUBDIR and "
            "PPSS_MASKS_SUBDIR to the extracted image and mask directories."
        )

    return sorted(pairs)


def _dino_embeddings(image_paths, model_name, batch_size=16):
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    embeddings = []

    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start:start + batch_size]
            images = []

            for path in batch_paths:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))

            inputs = processor(images=images, return_tensors="pt").to(device)
            output = model(**inputs).last_hidden_state[:, 0]
            embeddings.append(torch.nn.functional.normalize(output, dim=1).cpu())

    return torch.cat(embeddings).numpy()


def build_domain_manifest(ppss_root, pa100k_root, output_path):
    pairs = discover_ppss_pairs(
        ppss_root,
        PPSS_IMAGES_SUBDIR,
        PPSS_MASKS_SUBDIR,
    )
    pa_dataset = PADataset(root_dir=pa100k_root, split="train")
    pa_names = pa_dataset.df.iloc[:, 0].astype(str).tolist()

    if not pa_names:
        raise ValueError("PA-100K training split is empty.")

    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(TARGET_SAMPLE_SIZE, len(pa_names))
    selected = rng.choice(len(pa_names), size=sample_size, replace=False)
    pa_paths = [os.path.join(pa_dataset.image_dir, pa_names[index]) for index in selected]
    ppss_paths = [pair[0] for pair in pairs]

    embeddings = _dino_embeddings(ppss_paths + pa_paths, DINO_MODEL)
    ppss_embeddings = embeddings[:len(ppss_paths)]
    pa_embeddings = embeddings[len(ppss_paths):]

    centroid = pa_embeddings.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
    similarities = ppss_embeddings @ centroid

    manifest = pd.DataFrame({
        "image_file": [os.path.relpath(pair[0], ppss_root) for pair in pairs],
        "mask_file": [os.path.relpath(pair[1], ppss_root) for pair in pairs],
        "domain_similarity": similarities,
        "keep": similarities >= DOMAIN_THRESHOLD,
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    manifest.to_csv(output_path, index=False)
    return manifest


def _sequence_id(filename):
    relative_parent = os.path.dirname(filename)

    if relative_parent:
        return relative_parent

    stem = os.path.splitext(os.path.basename(filename))[0]
    return re.sub(r"[_-]?\d+$", "", stem)


