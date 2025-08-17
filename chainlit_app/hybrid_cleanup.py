# hybrid_cleanup.py
# --------------------------------------------------------------------------------------------------
# „Hibrid” utófeldolgozás és keverés:
# - diff-maszk készítés (SD inpaint ↔ maskless ↔ eredeti)
# - régiónkénti döntés: SD-inpaint vs. LaMa (determinista) vs. maskless clean
# - morfológiai finomítás és peremkezelés (dilate/close/blur)
# - diagnosztika: IoU/fedés/terület metrikák (opcionális log)
#
# Beépített LaMa-fallback:
#   - Ha elérhető a saicinpainting (LaMa) telepítés, azt használjuk.
#   - Ha NINCS LaMa telepítve, automatikus visszaesés OpenCV inpaint-re (Telea).
#
# Környezeti változók (alapértékek zárójelben):
#   DIFF_BLUR_KSIZE (7), DIFF_MIN_AREA (1000), DIFF_EXTRA_DILATE (9)
#   DIFF_LAB_WEIGHT (0.6), DIFF_RGB_WEIGHT (0.4), DIFF_THRESH (None → Otsu)
#   LAMA_ENABLED (1), LAMA_DEVICE (cuda/cpu auto), LAMA_MODEL_DIR (./lama)
#   OPENCV_INPAINT_RADIUS (3)
#   REGION_TEXTURE_KSIZE (3), REGION_TEXTURE_THR (6.0)
#   DILATE_FURNITURE (2)   ← új: peremvédő dilate a bútor-maszkon
#   ALLOW_MASKLESS_INSIDE (0) ← új: engedjük-e maskless keverést a bútoron belül
#   FORCE_INPAINT_ONLY (0)    ← új: teljesen tiltsuk a maskless ágat
#   FINAL_CLOSE (0), FINAL_BLUR (0)
#   DEBUG_DIR (None → nem ment)
#
# Kimeneti fő-API:
#   smart_hybrid_blend(orig_bgr, sd_inpaint_bgr, maskless_bgr, furniture_mask_u8, params=None) -> out_bgr
#   - orig_bgr: eredeti BGR
#   - sd_inpaint_bgr: SD inpainting eredmény (ugyanakkora méret)
#   - maskless_bgr: mask nélküli „clean” (img2img) eredmény
#   - furniture_mask_u8: {0,255} maszk, hol kell eltávolítani (SAM/DINO-s maszk)
#   - params: opcionális dict, minden paraméter felülírható kulcs=érték formában
# --------------------------------------------------------------------------------------------------

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Dict

import numpy as np
import cv2 as cv


def _resize_to(img: np.ndarray, W: int, H: int, is_mask: bool = False) -> np.ndarray:
    """Ha nem (H,W), átméretezi. Maszkhoz NEAREST, képekhez CUBIC."""
    if img is None:
        raise ValueError("Resize: üres kép.")
    if img.shape[:2] == (H, W):
        return img
    interp = cv.INTER_NEAREST if is_mask else cv.INTER_CUBIC
    return cv.resize(img, (W, H), interpolation=interp)


def _ensure_u8(img: np.ndarray) -> np.ndarray:
    """Biztosítsd az uint8 típust [0,255] tartománnyal."""
    if img.dtype == np.uint8:
        return img
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


# =========================
# Konfigurációs struktúra
# =========================

@dataclass
class HybridParams:
    # --- diff mask ---
    diff_blur_ksize: int = int(os.getenv("DIFF_BLUR_KSIZE", "7"))
    diff_min_area: int = int(os.getenv("DIFF_MIN_AREA", "1000"))
    diff_extra_dilate: int = int(os.getenv("DIFF_EXTRA_DILATE", "9"))
    diff_lab_weight: float = float(os.getenv("DIFF_LAB_WEIGHT", "0.6"))
    diff_rgb_weight: float = float(os.getenv("DIFF_RGB_WEIGHT", "0.4"))
    diff_thresh: Optional[int] = None if os.getenv("DIFF_THRESH", "").strip() == "" else int(os.getenv("DIFF_THRESH"))

    # --- LaMa / OpenCV inpaint ---
    lama_enabled: bool = bool(int(os.getenv("LAMA_ENABLED", "1")))
    lama_device: Optional[str] = os.getenv("LAMA_DEVICE", None)  # None → auto
    lama_model_dir: str = os.getenv("LAMA_MODEL_DIR", "./lama")
    opencv_inpaint_radius: int = int(os.getenv("OPENCV_INPAINT_RADIUS", "3"))

    # --- régiónkénti döntéshez textúra-heurisztika ---
    region_texture_ksize: int = int(os.getenv("REGION_TEXTURE_KSIZE", "3"))
    region_texture_thr: float = float(os.getenv("REGION_TEXTURE_THR", "6.0"))

    # --- végső morfológia/élsimítás ---
    final_close: int = int(os.getenv("FINAL_CLOSE", "0"))
    final_blur: int = int(os.getenv("FINAL_BLUR", "0"))

    # --- peremvédelem / logikai kapcsolók (ÚJ) ---
    dilate_furniture: int = int(os.getenv("DILATE_FURNITURE", "2"))
    allow_maskless_inside: bool = bool(int(os.getenv("ALLOW_MASKLESS_INSIDE", "0")))
    force_inpaint_only: bool = bool(int(os.getenv("FORCE_INPAINT_ONLY", "0")))

    # --- debug ---
    debug_dir: Optional[str] = os.getenv("DEBUG_DIR", None)


def _merge_params(defaults: HybridParams, override: Optional[Dict]) -> HybridParams:
    if not override:
        return defaults
    d = defaults.__dict__.copy()
    for k, v in override.items():
        if k in d:
            d[k] = v
    return HybridParams(**d)


# =========================
# Hasznos segédfüggvények
# =========================

def _to_u8(mask_like: np.ndarray) -> np.ndarray:
    """Tetszőleges maszk -> {0,255} uint8."""
    if mask_like.dtype == np.uint8:
        return np.where(mask_like > 0, 255, 0).astype(np.uint8)
    return (mask_like.astype(np.float32) > 0).astype(np.uint8) * 255


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    """RGB-t BGR-re konvertál, BGR marad BGR. (OpenCV-kompatibilitás)"""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Hibás kép alak: {img.shape}, elvárt [H,W,3].")
    return img


def _maybe_write_debug(path: Optional[str], name: str, arr: np.ndarray) -> None:
    if not path:
        return
    os.makedirs(path, exist_ok=True)
    cv.imwrite(os.path.join(path, name), arr)


def _laplacian_texture_score(gray: np.ndarray, ksize: int) -> np.ndarray:
    """Egyszerű textúra-mérő: Laplacian abs, majd normalizálás [0,255]-re."""
    lap = cv.Laplacian(gray, cv.CV_32F, ksize=ksize)
    lap = np.abs(lap)
    mn, mx = float(lap.min()), float(lap.max())
    if mx - mn < 1e-6:
        return np.zeros_like(gray, dtype=np.uint8)
    norm = (255.0 * (lap - mn) / (mx - mn)).astype(np.uint8)
    return norm


def _largest_cc(mask_u8: np.ndarray) -> np.ndarray:
    """Visszaadja a legnagyobb összefüggő komponens maszkját (0/255)."""
    m = (mask_u8 > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv.connectedComponentsWithStats(m, 8, cv.CV_32S)
    if num_labels <= 1:
        return mask_u8
    areas = stats[1:, 4]
    largest = 1 + int(np.argmax(areas))
    out = (labels == largest).astype(np.uint8) * 255
    return out


# ==========================================
# Különbség-maszk az eredmények összevetéséhez
# ==========================================

def make_diff_mask(
    orig_bgr: np.ndarray,
    sd_inpaint_bgr: np.ndarray,
    maskless_bgr: np.ndarray,
    params: Optional[HybridParams] = None,
    roi_mask_u8: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    LAB+RGB különbségre épülő maszk. Otsu (ha DIFF_THRESH nincs set), morfológia és minimum terület.
    Kimenet: {0,255} u8.
    Ha roi_mask_u8 meg van adva, a diff csak azon a területen érvényes.
    """
    p = params or HybridParams()

    # konzisztens méret és dtype ellenőrzés
    H, W = orig_bgr.shape[:2]
    sd_inpaint_bgr = _resize_to(_ensure_u8(sd_inpaint_bgr), W, H, is_mask=False)
    maskless_bgr   = _resize_to(_ensure_u8(maskless_bgr),   W, H, is_mask=False)
    orig_bgr       = _ensure_u8(orig_bgr)

    # LAB diff
    lab1 = cv.cvtColor(orig_bgr, cv.COLOR_BGR2LAB)
    lab2 = cv.cvtColor(sd_inpaint_bgr, cv.COLOR_BGR2LAB)
    d_lab = cv.absdiff(lab1, lab2).astype(np.float32)
    d_lab = cv.cvtColor(d_lab, cv.COLOR_BGR2GRAY)

    # RGB diff (maskless-szel is érdemes nézni)
    d_rgb_1 = cv.absdiff(orig_bgr, sd_inpaint_bgr).astype(np.float32)
    d_rgb_1 = cv.cvtColor(d_rgb_1, cv.COLOR_BGR2GRAY)
    d_rgb_2 = cv.absdiff(orig_bgr, maskless_bgr).astype(np.float32)
    d_rgb_2 = cv.cvtColor(d_rgb_2, cv.COLOR_BGR2GRAY)
    d_rgb = 0.5 * (d_rgb_1 + d_rgb_2)

    # súlyozott összeg
    d = p.diff_lab_weight * d_lab + p.diff_rgb_weight * d_rgb

    # simítás
    if p.diff_blur_ksize > 1:
        d = cv.GaussianBlur(d, (p.diff_blur_ksize, p.diff_blur_ksize), 0)

    d_u8 = cv.normalize(d, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    # küszöbölés
    if p.diff_thresh is None:
        _, th = cv.threshold(d_u8, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    else:
        _, th = cv.threshold(d_u8, int(p.diff_thresh), 255, cv.THRESH_BINARY)

    # morfológia és kis komponensek törlése
    if p.diff_extra_dilate > 0:
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (p.diff_extra_dilate, p.diff_extra_dilate))
        th = cv.dilate(th, k, iterations=1)

    num, labels, stats, _ = cv.connectedComponentsWithStats((th > 0).astype(np.uint8), 8)
    keep = np.zeros_like(th, dtype=np.uint8)
    for i in range(1, num):
        area = stats[i, 4]
        if area >= p.diff_min_area:
            keep[labels == i] = 255

    # Ha van ROI (pl. furniture), azon kívül vágjuk le
    if roi_mask_u8 is not None:
        roi = _to_u8(_resize_to(roi_mask_u8, W, H, is_mask=True))
        keep = cv.bitwise_and(keep, roi)

    return keep


# ==========================================
# LaMa inpaint (fallback OpenCV Telea)
# ==========================================

_LAMA_OK = None
_LAMA_PIPE = None


def _init_lama_if_possible(params: HybridParams) -> bool:
    global _LAMA_OK, _LAMA_PIPE
    if _LAMA_OK is not None:
        return _LAMA_OK
    try:
        # Próbáljuk a lama-cleaner/saicinpainting stílusú pipeline-okat
        import torch
        from saicinpainting.training.trainers import load_checkpoint
        from saicinpainting.evaluation.data import pad_img_to_modulo
        from omegaconf import OmegaConf

        device = params.lama_device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        model_dir = params.lama_model_dir
        config_path = os.path.join(model_dir, "config.yaml")
        weight_path = os.path.join(model_dir, "models", "best.ckpt")
        if not (os.path.isfile(config_path) and os.path.isfile(weight_path)):
            _LAMA_OK = False
            _LAMA_PIPE = None
            return False

        cfg = OmegaConf.load(config_path)
        train_config = cfg.training_model
        _LAMA_PIPE = load_checkpoint(train_config, weight_path, map_location=device)
        _LAMA_PIPE.freeze()
        _LAMA_OK = True
        return True
    except Exception:
        _LAMA_OK = False
        _LAMA_PIPE = None
        return False


def inpaint_lama(image_bgr: np.ndarray, mask_u8: np.ndarray, params: Optional[HybridParams] = None) -> np.ndarray:
    """
    LaMa inpaint – ha elérhető; különben OpenCV Telea fallback.
    Bemenet: BGR kép, {0,255} maszk (fehér = inpaintelendő)
    Kimenet: BGR
    """
    p = params or HybridParams()
    mask = _to_u8(mask_u8)
    if _init_lama_if_possible(p):
        import torch
        from saicinpainting.evaluation.data import pad_img_to_modulo

        device = next(_LAMA_PIPE.parameters()).device
        img_rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
        img = (img_rgb.astype(np.float32) / 255.0)
        m = (mask.astype(np.float32) / 255.0)

        # (H,W,3) -> (1,3,H,W), maszk: (1,1,H,W)
        img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
        m_t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)

        # LaMa igényelheti a 8/16 oszthatóságot
        (img_t, m_t), _ = pad_img_to_modulo([img_t, m_t], 8, mode="reflect")
        with torch.no_grad():
            out = _LAMA_PIPE(inp_img=img_t, inpaint_mask=m_t)
        out = out["inpainted"].clamp(0, 1)
        out = out[:, :, : image_bgr.shape[0], : image_bgr.shape[1]]
        out_np = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        return cv.cvtColor(out_np, cv.COLOR_RGB2BGR)

    # Fallback: OpenCV Telea
    return cv.inpaint(image_bgr, (mask > 0).astype(np.uint8) * 255, p.opencv_inpaint_radius, cv.INPAINT_TELEA)


# ==========================================
# Régiónkénti döntés és végső keverés
# ==========================================

def _regionwise_choice(
    orig_bgr: np.ndarray,
    sd_inpaint_bgr: np.ndarray,
    maskless_bgr: np.ndarray,
    lama_bgr: Optional[np.ndarray],
    diff_mask_u8: np.ndarray,
    furniture_mask_u8: np.ndarray,
    params: HybridParams
) -> np.ndarray:
    """
    Pixel-szintű kiválasztó maszk SD vs. LaMa vs. maskless között.
    Heurisztika:
      - alap: SD inpaint
      - ha diff túl nagy és textúra alacsony → LaMa
      - ha diff kicsi → maskless (ha engedélyezett)
    Kimenet: uint8 kódolt „forrás”:
      1 = SD-inpaint, 2 = LaMa, 3 = maskless, 0 = eredeti (furniture_mask=0 eset)
    """
    H, W = orig_bgr.shape[:2]
    furniture = (furniture_mask_u8 > 0).astype(np.uint8)
    diff = (diff_mask_u8 > 0).astype(np.uint8)

    gray = cv.cvtColor(orig_bgr, cv.COLOR_BGR2GRAY)
    tex = _laplacian_texture_score(gray, params.region_texture_ksize)
    tex_f = tex.astype(np.float32) / 255.0

    choice = np.zeros((H, W), dtype=np.uint8)

    # alap: SD a furniture pixeleken
    choice[furniture > 0] = 1

    # LaMa alacsony textúrájú és erős diff területeken
    low_texture = (tex_f < (params.region_texture_thr / 10.0)).astype(np.uint8)
    use_lama = ((diff > 0) & (furniture > 0) & (low_texture > 0))
    if lama_bgr is not None:
        choice[use_lama > 0] = 2

    # Maskless csak akkor, ha kifejezetten engedélyezett ÉS kicsi a diff
    if params.allow_maskless_inside and not params.force_inpaint_only:
        if params.diff_blur_ksize > 1:
            neg = cv.GaussianBlur((1 - diff).astype(np.float32),
                                  (params.diff_blur_ksize, params.diff_blur_ksize), 0)
            neg = (neg > 0.8).astype(np.uint8)
        else:
            neg = (diff == 0).astype(np.uint8)
        use_maskless = ((neg > 0) & (furniture > 0))
        choice[use_maskless > 0] = 3

    # Biztonság: a választás csak a bútoron belül érvényes
    choice[furniture == 0] = 0
    return choice


def smart_hybrid_blend(
    orig_bgr: np.ndarray,
    sd_inpaint_bgr: np.ndarray,
    maskless_bgr: np.ndarray,
    furniture_mask_u8: np.ndarray,
    params: Optional[dict] = None
) -> np.ndarray:
    """
    Végső keverés:
      1) diff maszk készítése (csak a furniture területen)
      2) LaMa inpaint (ha engedélyezett)
      3) régiónkénti döntés SD vs. LaMa vs. maskless (opcionálisan tiltva)
      4) keverés és perem-simítás, kizárólag a bútor-maszk területén
    """
    p = _merge_params(HybridParams(), params)

    # --- MÉRET- és TÍPUS-KONZISZTENCIA ---
    H, W = orig_bgr.shape[:2]
    orig_bgr       = _ensure_u8(orig_bgr)
    sd_inpaint_bgr = _resize_to(_ensure_u8(sd_inpaint_bgr), W, H, is_mask=False)
    maskless_bgr   = _resize_to(_ensure_u8(maskless_bgr),   W, H, is_mask=False)
    furniture      = _resize_to(_to_u8(furniture_mask_u8),  W, H, is_mask=True)

    # Vékony peremvédelem (elhúzás/feather előtt): kis dilate a furniture maszkra
    if p.dilate_furniture > 0:
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (p.dilate_furniture, p.dilate_furniture))
        furniture = cv.dilate((furniture > 0).astype(np.uint8) * 255, k, iterations=1)

    _maybe_write_debug(p.debug_dir, "00_furniture_mask.png", furniture)

    # Diff csak a furniture régióban
    diff_mask = make_diff_mask(orig_bgr, sd_inpaint_bgr, maskless_bgr, p, roi_mask_u8=furniture)
    _maybe_write_debug(p.debug_dir, "01_diff_mask.png", diff_mask)

    # LaMa (opcionális)
    lama_img = None
    if p.lama_enabled:
        try:
            lama_img = inpaint_lama(orig_bgr, furniture, p)
            _maybe_write_debug(p.debug_dir, "02_lama.png", lama_img)
        except Exception:
            lama_img = None

    # Régiónkénti választás
    choice = _regionwise_choice(orig_bgr, sd_inpaint_bgr, maskless_bgr, lama_img, diff_mask, furniture, p)
    _maybe_write_debug(p.debug_dir, "03_choice_raw.png", (choice * 80).astype(np.uint8))

    # Ha force_inpaint_only: maszkold ki teljesen a maskless ágat
    if p.force_inpaint_only:
        choice[choice == 3] = 1  # maskless → SD

    # Végső keverés
    out = orig_bgr.copy()

    # Forrásmaszkok (és BIZTONSÁG: AND a furniture-rel)
    sd_mask = ((choice == 1).astype(np.uint8) * 255)
    lama_mask = ((choice == 2).astype(np.uint8) * 255)
    maskless_mask = ((choice == 3).astype(np.uint8) * 255)

    furniture_bin = (furniture > 0).astype(np.uint8) * 255
    sd_mask = cv.bitwise_and(sd_mask, furniture_bin)
    lama_mask = cv.bitwise_and(lama_mask, furniture_bin)
    maskless_mask = cv.bitwise_and(maskless_mask, furniture_bin)

    # Peremek simítása (feather)
    def _feather(mk: np.ndarray, r: int = 5) -> np.ndarray:
        if r <= 0:
            return mk
        return cv.GaussianBlur(mk, (r * 2 + 1, r * 2 + 1), 0)

    sd_mask = _feather(sd_mask, 3)
    lama_mask = _feather(lama_mask, 3)
    maskless_mask = _feather(maskless_mask, 3)

    # Súlyok
    w_sd = sd_mask.astype(np.float32) / 255.0
    w_lama = lama_mask.astype(np.float32) / 255.0
    w_maskless = maskless_mask.astype(np.float32) / 255.0
    w_sum = np.clip(w_sd + w_lama + w_maskless, 1e-6, 1.0)

    # Kompozit (maskless ág csak akkor számít, ha nincs tiltva)
    comp = (
        (sd_inpaint_bgr.astype(np.float32) * w_sd[:, :, None]) +
        ((lama_img if lama_img is not None else sd_inpaint_bgr).astype(np.float32) * w_lama[:, :, None]) +
        (maskless_bgr.astype(np.float32) * w_maskless[:, :, None])
    ) / w_sum[:, :, None]
    comp = comp.astype(np.uint8)

    # Csak a furniture területet írjuk vissza
    comp_final = out.copy()
    comp_final[furniture_bin > 0] = comp[furniture_bin > 0]

    # Végső szépítés (opcionális)
    if p.final_close > 0:
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (p.final_close, p.final_close))
        comp_final = cv.morphologyEx(comp_final, cv.MORPH_CLOSE, k)
    if p.final_blur > 0:
        comp_final = cv.GaussianBlur(comp_final, (p.final_blur | 1, p.final_blur | 1), 0)

    _maybe_write_debug(p.debug_dir, "04_out.png", comp_final)
    return comp_final


# ==========================================
# Diagnosztika / IoU
# ==========================================

def mask_iou(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    a = (a_u8 > 0).astype(np.uint8)
    b = (b_u8 > 0).astype(np.uint8)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


# ==========================================
# Parancssori kipróbálás
# ==========================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hibrid utófeldolgozás (SD inpaint + LaMa + maskless)")
    parser.add_argument("--orig", required=True, help="Eredeti kép (BGR olvasás OpenCV-vel).")
    parser.add_argument("--sd", required=True, help="SD inpaint kimenet.")
    parser.add_argument("--maskless", required=True, help="Mask nélküli clean (img2img) kimenet.")
    parser.add_argument("--fmask", required=True, help="Furniture maszk (0/255).")
    parser.add_argument("--out", default="hybrid_out.png", help="Kimeneti kép.")
    parser.add_argument("--debug", default=None, help="Debug könyvtár.")
    parser.add_argument("--force_inpaint_only", action="store_true", help="Tiltsa a maskless ágat.")
    parser.add_argument("--allow_maskless_inside", action="store_true", help="Engedje a maskless keverést a bútoron belül.")
    args = parser.parse_args()

    orig = cv.imread(args.orig, cv.IMREAD_COLOR)
    sd = cv.imread(args.sd, cv.IMREAD_COLOR)
    maskless = cv.imread(args.maskless, cv.IMREAD_COLOR)
    fmask = cv.imread(args.fmask, cv.IMREAD_GRAYSCALE)

    if orig is None or sd is None or maskless is None or fmask is None:
        raise SystemExit("Nem sikerült beolvasni valamelyik bemenetet.")

    hp = HybridParams(
        debug_dir=args.debug,
        force_inpaint_only=bool(args.force_inpaint_only),
        allow_maskless_inside=bool(args.allow_maskless_inside),
    )
    out = smart_hybrid_blend(orig, sd, maskless, fmask, params=hp.__dict__)
    cv.imwrite(args.out, out)
    print(f"Kész: {args.out}")

