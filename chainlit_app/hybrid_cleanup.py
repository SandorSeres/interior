"""
Hibrid szobatisztítás segédek:
- Eredeti és maskless clean különbsége → diff maszk
- SAM maszk metszése a diff maszkkal → final maszk
- Hibrid összefésülés: az eredeti képen a final maszk pixeleit lecseréljük a maskless clean megfelelő pixeleire
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _load_rgb(path: str | Path) -> np.ndarray:
    """PIL-lel tölt, RGB numpy (H,W,3), uint8."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)

def _save_mask(mask: np.ndarray, path: str | Path) -> str:
    """Bináris/8bit maszk mentése PNG-be."""
    path = Path(path)
    _ensure_dir(path.parent)
    Image.fromarray(mask).save(path)
    return str(path.resolve())

def _save_rgb(arr: np.ndarray, path: str | Path) -> str:
    path = Path(path)
    _ensure_dir(path.parent)
    Image.fromarray(arr).save(path)
    return str(path.resolve())

def _to_same_size(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """a és b képeket az a méretére igazítja (b → a mérete)."""
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    if (ha, wa) == (hb, wb):
        return a, b
    b_resized = cv2.resize(b, (wa, ha), interpolation=cv2.INTER_LINEAR)
    return a, b_resized

def make_diff_mask(
    orig_path: str | Path,
    maskless_path: str | Path,
    out_mask_path: str | Path,
    blur_ksize: int = 5,
    min_area: int = 600,
    morph_kernel: int = 5,
) -> str:
    """
    Különbség-maszk képzése: ahol a maskless clean láthatóan megváltoztatja az eredetit,
    ott 1, különben 0. LAB+grayscale különbséget kombinálunk, Otsu küszöbölés + morfológia.
    """
    a = _load_rgb(orig_path)
    b = _load_rgb(maskless_path)
    a, b = _to_same_size(a, b)

    # LAB különbség (fényesség + krominancia érzékenyebb beltérre)
    a_lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    b_lab = cv2.cvtColor(b, cv2.COLOR_RGB2LAB)
    d_lab = cv2.absdiff(a_lab, b_lab)
    d_lab = cv2.cvtColor(d_lab, cv2.COLOR_LAB2BGR)  # vissza BGR, hogy legyen 3 csatorna
    d_lab_gray = cv2.cvtColor(d_lab, cv2.COLOR_BGR2GRAY)

    # sima RGB különbség (kiegészítés)
    d_rgb = cv2.absdiff(a, b)
    d_rgb_gray = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2GRAY)

    # kombináció
    d = cv2.addWeighted(d_lab_gray, 0.6, d_rgb_gray, 0.4, 0)

    # enyhe blur → Otsu küszöb
    if blur_ksize and blur_ksize > 0:
        d = cv2.GaussianBlur(d, (blur_ksize, blur_ksize), 0)
    _, th = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # morfológiai tisztítás
    if morph_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=1)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=1)

    # kis szemcsék eltávolítása
    nb, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    clean = np.zeros_like(th)
    for i in range(1, nb):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            clean[labels == i] = 255

    return _save_mask(clean, out_mask_path)

def merge_masks_and(
    sam_mask_path: str | Path,
    diff_mask_path: str | Path,
    out_final_mask_path: str | Path,
    extra_erode: int = 0,
    extra_dilate: int = 6,
) -> str:
    """
    VÉGSŐ maszk = SAM maszk ∩ diff maszk.
    Kis dilatálás segít, hogy legyen átfedés az inpaintinghez/keveréshez.
    """
    sam = np.array(Image.open(sam_mask_path).convert("L"))
    dif = np.array(Image.open(diff_mask_path).convert("L"))

    # méret egyeztetés
    h, w = sam.shape[:2]
    dif = cv2.resize(dif, (w, h), interpolation=cv2.INTER_NEAREST)

    # binarizálás biztonságból
    _, sam_bin = cv2.threshold(sam, 127, 255, cv2.THRESH_BINARY)
    _, dif_bin = cv2.threshold(dif, 127, 255, cv2.THRESH_BINARY)

    fin = cv2.bitwise_and(sam_bin, dif_bin)

    if extra_erode > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (extra_erode, extra_erode))
        fin = cv2.erode(fin, k, iterations=1)
    if extra_dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (extra_dilate, extra_dilate))
        fin = cv2.dilate(fin, k, iterations=1)

    return _save_mask(fin, out_final_mask_path)

def hybrid_blend(
    orig_path: str | Path,
    maskless_path: str | Path,
    final_mask_path: str | Path,
    out_path: str | Path,
) -> str:
    """
    Hibrid kompozit: az orig képen a final maszkos pixeleket lecseréljük a maskless clean megfelelő pixeleire.
    """
    a = _load_rgb(orig_path)
    b = _load_rgb(maskless_path)
    a, b = _to_same_size(a, b)

    m = np.array(Image.open(final_mask_path).convert("L"))
    m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)

    m3 = np.stack([m, m, m], axis=-1)  # 3 csatornás maszk
    out = np.where(m3 > 0, b, a).astype(np.uint8)
    return _save_rgb(out, out_path)

