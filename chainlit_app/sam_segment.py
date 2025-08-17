# sam_segment.py
# --------------------------------------------------------------------------------------
# Bútor-szegmentálás (szoba képeken) GroundingDINO → SAM finommaszk + teljes képes SAM
# - Osztály-tudatos előszűrés GroundingDINO-val (pl. "chair, sofa, table, ...")
# - Dobozokra (ROI) SAM finommaszk
# - Teljes-képes SAM automata maszk generátor (kiegészítőként)
# - Heurisztikák (terület, aspektus, téglalap-kitöltés, centroid_y) + morfológia
# - Végső maszk = (DINO→SAM maszkok) ∪ (teljes-képes SAM-ből elfogadott maszkok)
#
# Használat:
#   from sam_segment import run_sam_segmentation, SamSegConfig
#   cfg = SamSegConfig()  # env változókból is felvesz defaults-t, lásd alább
#   mask_u8 = run_sam_segmentation(image_bgr_or_rgb, cfg)  # np.uint8 [H,W], 0/255
#
# Függőségek:
#   pip install opencv-python numpy torch pillow
#   pip install git+https://github.com/facebookresearch/segment-anything.git
#   pip install groundingdino  (vagy a hivatalos repo telepítési útmutatója szerint)
#
# FONTOS: Modellek
#   - SAM checkpoint (env: SAM_CHECKPOINT), pl. "sam_vit_h.pth", variáns: SAM_VARIANT=vit_h
#   - GroundingDINO config és weights:
#       GROUNDING_DINO_CONFIG=.../GroundingDINO_SwinT_OGC.py
#       GROUNDING_DINO_WEIGHTS=.../groundingdino_swint_ogc.pth
#
# A kód kegyes: ha DINO nincs/hibás, visszaesik teljes-képes SAM-re.
# --------------------------------------------------------------------------------------

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import cv2 as cv
import torch
from PIL import Image

# --- SAM importok ---
try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
except Exception as e:
    raise ImportError(
        "Hiányzik a 'segment_anything' csomag. Telepítsd: "
        "pip install git+https://github.com/facebookresearch/segment-anything.git"
    ) from e

# --- GroundingDINO (opcionális) ---
_HAVE_DINO = True
try:
    from groundingdino.util.inference import load_model as dino_load_model
    from groundingdino.util.inference import predict as dino_predict
except Exception:
    _HAVE_DINO = False


# ======================================================================================
# Konfiguráció
# ======================================================================================

@dataclass
class SamSegConfig:
    # --- Bemenet formátuma: a futó rendszeredben legtöbbször OpenCV BGR jön ---
    #   'bgr'  → BGR-ből RGB-t készítünk
    #   'rgb'  → már RGB, nem nyúlunk a csatornákhoz
    input_format: str = os.getenv("SAM_INPUT_FORMAT", "bgr").lower()

    # --- DINO paraméterek (osztály-tudatos doboz detektálás) ---
    use_dino: bool = bool(int(os.getenv("USE_DINO_SAM", "1")))
    dino_config: str = os.getenv("GROUNDING_DINO_CONFIG", "")
    dino_weights: str = os.getenv("GROUNDING_DINO_WEIGHTS", "")
    furniture_prompt: str = os.getenv(
        "FURNITURE_PROMPT",
        "chair, sofa, table, cabinet, bed, lamp, shelf, wardrobe, tv, rug"
    )
    dino_box_threshold: float = float(os.getenv("DINO_BOX_THR", "0.30"))
    dino_text_threshold: float = float(os.getenv("DINO_TEXT_THR", "0.25"))
    dino_min_rel_conf: float = float(os.getenv("DINO_MIN_REL_CONF", "0.30"))
    dino_min_box_area_ratio: float = float(os.getenv("DINO_MIN_BOX_AREA", "0.0015"))
    dino_nms_iou: float = float(os.getenv("DINO_NMS_IOU", "0.45"))  # egyszerű NMS átfedés küszöb

    # --- SAM model ---
    sam_variant: str = os.getenv("SAM_VARIANT", "vit_h")  # vit_h / vit_l / vit_b
    sam_checkpoint: str = os.getenv("SAM_CHECKPOINT", "sam_vit_h.pth")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Teljes-képes SAM automata beállítások
    sam_points_per_side: int = int(os.getenv("SAM_PPS", "32"))
    sam_pred_iou: float = float(os.getenv("SAM_PRED_IOU", "0.86"))
    sam_stability_score: float = float(os.getenv("SAM_STABILITY", "0.92"))
    sam_min_region_area: int = int(os.getenv("SAM_MIN_REGION_AREA", "2500"))

    # Heurisztikák a maszkok szűrésére (arányok a képmérethez viszonyítva)
    min_area_ratio: float = float(os.getenv("SAM_MIN_AREA_RATIO", "0.0020"))
    centroid_y_min_ratio: float = float(os.getenv("SAM_CY_MIN", "0.30"))
    max_box_aspect: float = float(os.getenv("SAM_MAX_ASPECT", "3.5"))
    max_box_fill_for_rect: float = float(os.getenv("SAM_MAX_RECT_FILL", "0.80"))
    exclude_touch_top: bool = bool(int(os.getenv("SAM_EXCL_TOUCH_TOP", "1")))
    exclude_touch_left_right: bool = bool(int(os.getenv("SAM_EXCL_TOUCH_LR", "1")))
    edge_margin_px: int = int(os.getenv("SAM_EDGE_MARGIN", "8"))

    # Morfológia (maszk tisztítás)
    dilate_px: int = int(os.getenv("SAM_DILATE", "14"))
    close_px: int = int(os.getenv("SAM_CLOSE", "5"))
    open_px: int = int(os.getenv("SAM_OPEN", "0"))

    # Debug mentés
    debug_dir: Optional[str] = os.getenv("SAM_DEBUG_DIR", None)


# ======================================================================================
# Segédfüggvények
# ======================================================================================

def _ensure_rgb(image: np.ndarray, input_format: str) -> np.ndarray:
    """
    Bemenet: BGR vagy RGB, kimenet: RGB uint8.
    A konverziót az input_format alapján végezzük (bgr/rgb).
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Hibás kép alak: {image.shape}, RGB/BGR 3 csatorna kell.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if input_format == "bgr":
        return cv.cvtColor(image, cv.COLOR_BGR2RGB)
    return image  # már RGB

def _to_u8_mask(mask_bool_or_u8: np.ndarray) -> np.ndarray:
    """Bool/0..255 → {0,255} uint8."""
    if mask_bool_or_u8.dtype == np.bool_:
        return (mask_bool_or_u8.astype(np.uint8)) * 255
    if mask_bool_or_u8.dtype == np.uint8:
        return np.where(mask_bool_or_u8 > 0, 255, 0).astype(np.uint8)
    return np.where(mask_bool_or_u8 > 0, 255, 0).astype(np.uint8)

def _morph(mask_u8: np.ndarray, dilate_px: int, close_px: int, open_px: int) -> np.ndarray:
    """Maszk morfológiai tisztítása."""
    m = _to_u8_mask(mask_u8)
    if open_px > 0:
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (open_px, open_px))
        m = cv.morphologyEx(m, cv.MORPH_OPEN, k)
    if close_px > 0:
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (close_px, close_px))
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, k)
    if dilate_px > 0:
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (dilate_px, dilate_px))
        m = cv.dilate(m, k, iterations=1)
    return _to_u8_mask(m)

def _mask_area(mask_u8: np.ndarray) -> int:
    return int((mask_u8 > 0).sum())

def _bbox_from_mask(mask_u8: np.ndarray) -> Tuple[int, int, int, int]:
    """Bounding box (x, y, w, h); üresnél (0,0,0,0)."""
    ys, xs = np.where(mask_u8 > 0)
    if xs.size == 0 or ys.size == 0:
        return (0, 0, 0, 0)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)

def _centroid(mask_u8: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.where(mask_u8 > 0)
    if xs.size == 0:
        return (float("nan"), float("nan"))
    return float(xs.mean()), float(ys.mean())

def _touches_edges(mask_u8: np.ndarray, margin_px: int) -> Tuple[bool, bool, bool, bool]:
    H, W = mask_u8.shape[:2]
    top = (mask_u8[:margin_px, :] > 0).any()
    bottom = (mask_u8[H - margin_px :, :] > 0).any()
    left = (mask_u8[:, :margin_px] > 0).any()
    right = (mask_u8[:, W - margin_px :] > 0).any()
    return bool(top), bool(bottom), bool(left), bool(right)

def _rect_fill_ratio(mask_u8: np.ndarray) -> float:
    x, y, w, h = _bbox_from_mask(mask_u8)
    if w <= 0 or h <= 0:
        return 0.0
    area = _mask_area(mask_u8)
    return float(area) / float(w * h)

def _apply_mask_filters(mask_u8: np.ndarray, H: int, W: int, cfg: SamSegConfig) -> bool:
    """Eldönti, hogy a maszk bútor-gyanús-e (elfogadjuk-e)."""
    if mask_u8 is None or mask_u8.size == 0:
        return False
    area = _mask_area(mask_u8)
    if area < cfg.min_area_ratio * H * W:
        return False

    x, y, w, h = _bbox_from_mask(mask_u8)
    if w <= 0 or h <= 0:
        return False
    aspect = max(w / (h + 1e-6), h / (w + 1e-6))
    if aspect > cfg.max_box_aspect:
        return False

    fill = _rect_fill_ratio(mask_u8)
    if fill > cfg.max_box_fill_for_rect:
        return False

    cx, cy = _centroid(mask_u8)
    if not (cy == cy):  # nan check
        return False
    if (cy / float(H)) < cfg.centroid_y_min_ratio:
        return False

    top, bottom, left, right = _touches_edges(mask_u8, cfg.edge_margin_px)
    if cfg.exclude_touch_top and top:
        return False
    if cfg.exclude_touch_left_right and (left or right):
        return False

    return True

def _save_debug_mask(path: str, mask_u8: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv.imwrite(path, _to_u8_mask(mask_u8))

def _iou_xyxy(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1 + 1)
    ih = max(0, inter_y2 - inter_y1 + 1)
    inter = iw * ih
    aarea = max(0, (ax2 - ax1 + 1) * (ay2 - ay1 + 1))
    barea = max(0, (bx2 - bx1 + 1) * (by2 - by1 + 1))
    union = aarea + barea - inter
    if union <= 0:
        return 0.0
    return inter / union

def _nms_xyxy(boxes_xyxy: List[Tuple[int,int,int,int]], scores: np.ndarray, iou_thr: float) -> List[int]:
    """Egyszerű NMS: visszaadja a megtartott indexeket."""
    if not boxes_xyxy:
        return []
    order = list(np.argsort(scores)[::-1])
    keep: List[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        rest = []
        for j in order:
            iou = _iou_xyxy(boxes_xyxy[i], boxes_xyxy[j])
            if iou < iou_thr:
                rest.append(j)
        order = rest
    return keep


# ======================================================================================
# Model betöltések
# ======================================================================================

@torch.no_grad()
def _load_sam(cfg: SamSegConfig) -> torch.nn.Module:
    if not os.path.isfile(cfg.sam_checkpoint):
        raise FileNotFoundError(
            f"SAM checkpoint nem található: {cfg.sam_checkpoint}. "
            f"Állítsd a SAM_CHECKPOINT környezeti változót."
        )
    variant = cfg.sam_variant.lower()
    if variant not in sam_model_registry:
        raise ValueError(f"Ismeretlen SAM variáns: {cfg.sam_variant} (próbáld: vit_h, vit_l, vit_b)")
    sam = sam_model_registry[variant](checkpoint=cfg.sam_checkpoint)
    sam = sam.to(device=cfg.device)
    sam.eval()
    return sam

@torch.no_grad()
def _load_dino(cfg: SamSegConfig):
    if not _HAVE_DINO:
        return None
    if not cfg.use_dino:
        return None
    if not (os.path.isfile(cfg.dino_config) and os.path.isfile(cfg.dino_weights)):
        return None
    try:
        model = dino_load_model(cfg.dino_config, cfg.dino_weights)
        return model
    except Exception:
        return None


# ======================================================================================
# GroundingDINO → dobozok
# ======================================================================================

@torch.no_grad()
def _detect_furniture_boxes_dino(image_rgb: np.ndarray, cfg: SamSegConfig) -> List[Tuple[int, int, int, int]]:
    """
    GroundingDINO-val dobozok detektálása a megadott furniture_prompt alapján.
    Visszatér: list of (x,y,w,h) pixelekben.
    Ha DINO nem elérhető/hibázik → üres lista.
    """
    model = _load_dino(cfg)
    if model is None:
        return []

    try:
        image_pil = Image.fromarray(image_rgb)
        boxes_xyxy, logits, phrases = dino_predict(
            model=model,
            image=image_pil,
            caption=cfg.furniture_prompt,
            box_threshold=cfg.dino_box_threshold,
            text_threshold=cfg.dino_text_threshold
        )
    except Exception:
        return []

    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return []

    boxes_xyxy = np.array(boxes_xyxy).astype(float)
    logits = np.array(logits).astype(float).reshape(-1) if logits is not None else np.zeros((len(boxes_xyxy),), dtype=float)
    # Sigmoid + relatív normalizálás
    confs = 1.0 / (1.0 + np.exp(-logits))
    if confs.max() > 0:
        confs = confs / confs.max()
    else:
        confs = np.ones_like(confs) * 0.5

    H, W = image_rgb.shape[:2]
    kept_xyxy: List[Tuple[int,int,int,int]] = []
    kept_scores: List[float] = []

    # Előszűrés (min area + rel conf), és képhatárra vágás
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        x1 = max(0, min(W - 1, int(round(x1))))
        y1 = max(0, min(H - 1, int(round(y1))))
        x2 = max(0, min(W - 1, int(round(x2))))
        y2 = max(0, min(H - 1, int(round(y2))))
        w = max(0, x2 - x1 + 1)
        h = max(0, y2 - y1 + 1)
        if w == 0 or h == 0:
            continue
        if (w * h) < (cfg.dino_min_box_area_ratio * H * W):
            continue
        if confs[i] < cfg.dino_min_rel_conf:
            continue
        kept_xyxy.append((x1, y1, x2, y2))
        kept_scores.append(confs[i])

    if not kept_xyxy:
        return []

    kept_scores_np = np.array(kept_scores, dtype=float)
    idxs = _nms_xyxy(kept_xyxy, kept_scores_np, cfg.dino_nms_iou)
    final_boxes: List[Tuple[int,int,int,int]] = []
    for j in idxs:
        x1, y1, x2, y2 = kept_xyxy[j]
        final_boxes.append((x1, y1, x2 - x1 + 1, y2 - y1 + 1))  # xywh

    return final_boxes


# ======================================================================================
# SAM finommaszkok dobozokra + teljes-képes SAM
# ======================================================================================

@torch.no_grad()
def _sam_masks_from_boxes(image_rgb: np.ndarray, boxes_xywh: List[Tuple[int, int, int, int]],
                          sam: torch.nn.Module, cfg: SamSegConfig) -> List[np.ndarray]:
    """
    SAM Predictor használata: minden dobozra maszk(ok), a legjobb kiválasztása.
    Visszatér: list of np.uint8 maszkok (0/255).
    """
    if not boxes_xywh:
        return []

    predictor = SamPredictor(sam)
    predictor.set_image(image_rgb)

    masks_out: List[np.ndarray] = []
    for (x, y, w, h) in boxes_xywh:
        x1, y1, x2, y2 = x, y, x + w - 1, y + h - 1
        box = np.array([x1, y1, x2, y2], dtype=np.float32)
        try:
            masks, scores, logits = predictor.predict(
                box=box[None, :],
                multimask_output=True
            )
        except Exception:
            continue
        if masks is None or len(masks) == 0:
            continue

        # rangsor: dobozon belüli kitöltés + score
        best_idx = 0
        best_rank = -1.0
        area_box = max(1, (w * h))
        for i, m in enumerate(masks):
            mu = _to_u8_mask(m.astype(np.uint8))
            roi = mu[y1 : y2 + 1, x1 : x2 + 1]
            fill = float((roi > 0).sum()) / float(area_box)
            sc = float(scores[i]) if scores is not None else 0.0
            rank = 0.7 * fill + 0.3 * sc
            if rank > best_rank:
                best_rank = rank
                best_idx = i

        best = _to_u8_mask(masks[best_idx].astype(np.uint8))
        masks_out.append(best)

    return masks_out

@torch.no_grad()
def _sam_auto_full(image_rgb: np.ndarray, sam: torch.nn.Module, cfg: SamSegConfig) -> List[np.ndarray]:
    """
    Teljes-képes automatikus maszk generálás (SAMAutomaticMaskGenerator).
    Visszatér: list of maszkok (np.uint8 0/255), üres lehet.
    """
    gen = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=cfg.sam_points_per_side,
        pred_iou_thresh=cfg.sam_pred_iou,
        stability_score_thresh=cfg.sam_stability_score,
        min_mask_region_area=cfg.sam_min_region_area
    )
    masks = gen.generate(image_rgb)
    out = []
    for md in masks:
        seg = md.get("segmentation", None)
        if seg is None:
            continue
        out.append(_to_u8_mask(seg.astype(np.uint8)))
    return out


# ======================================================================================
# Fő belépő: run_sam_segmentation
# ======================================================================================

@torch.no_grad()
def run_sam_segmentation(image_bgr_or_rgb: np.ndarray, cfg: Optional[SamSegConfig] = None) -> np.ndarray:
    """
    Bemenet: OpenCV BGR vagy RGB np.ndarray [H,W,3], dtype=uint8 (más dtype is elfogadott, konvertáljuk).
    Kimenet: np.uint8 maszk [H,W], {0,255}, ahol 255 = eltávolítandó (bútor).
    """
    if cfg is None:
        cfg = SamSegConfig()

    # 1) RGB-re váltás a megadott input_format szerint
    image_rgb = _ensure_rgb(image_bgr_or_rgb, cfg.input_format)
    H, W = image_rgb.shape[:2]

    # 2) SAM betöltés
    sam = _load_sam(cfg)

    # 3) DINO dobozok (ha elérhető és kért)
    boxes: List[Tuple[int, int, int, int]] = []
    if cfg.use_dino:
        boxes = _detect_furniture_boxes_dino(image_rgb, cfg)

    # 4) SAM finommaszkok a dobozokra
    masks_dino: List[np.ndarray] = _sam_masks_from_boxes(image_rgb, boxes, sam, cfg) if boxes else []

    # 5) Teljes-képes SAM maszkok
    masks_full: List[np.ndarray] = _sam_auto_full(image_rgb, sam, cfg)

    # 6) Maszkok szűrése heurisztikákkal
    accepted: List[np.ndarray] = []

    # 6/a) DINO→SAM maszkok (alapból elfogadóbbak)
    for m in masks_dino:
        mu = _morph(m, dilate_px=0, close_px=0, open_px=0)
        if _apply_mask_filters(mu, H, W, cfg):
            accepted.append(mu)

    # 6/b) Teljes-képes SAM maszkok
    for m in masks_full:
        mu = _morph(m, dilate_px=0, close_px=0, open_px=0)
        if _apply_mask_filters(mu, H, W, cfg):
            accepted.append(mu)

    # 7) Unió + végső morfológia
    if len(accepted) == 0:
        # Mentőöv: ha semmit nem fogadtunk el, vegyük a legnagyobb területű teljes-képes maszkot
        if len(masks_full) > 0:
            areas = [ _mask_area(x) for x in masks_full ]
            m = masks_full[int(np.argmax(areas))]
            accepted = [m]
        else:
            empty = np.zeros((H, W), dtype=np.uint8)
            if cfg.debug_dir:
                _save_debug_mask(os.path.join(cfg.debug_dir, "furniture_mask_empty.png"), empty)
            return empty

    union = np.zeros((H, W), dtype=np.uint8)
    for m in accepted:
        union = cv.bitwise_or(union, _to_u8_mask(m))

    # 8) Morfológia + tisztítás a végén
    union = _morph(union, dilate_px=cfg.dilate_px, close_px=cfg.close_px, open_px=cfg.open_px)

    # 9) Debug mentés (opcionális)
    if cfg.debug_dir:
        os.makedirs(cfg.debug_dir, exist_ok=True)
        if boxes:
            dbg = image_rgb.copy()
            for (x, y, w, h) in boxes:
                cv.rectangle(dbg, (x, y), (x + w - 1, y + h - 1), (255, 0, 0), 2)
            cv.imwrite(os.path.join(cfg.debug_dir, "dino_boxes_rgb.png"), cv.cvtColor(dbg, cv.COLOR_RGB2BGR))
        for i, m in enumerate(masks_dino):
            _save_debug_mask(os.path.join(cfg.debug_dir, f"mask_dino_{i:02d}.png"), _to_u8_mask(m))
        for i, m in enumerate(masks_full):
            _save_debug_mask(os.path.join(cfg.debug_dir, f"mask_full_{i:02d}.png"), _to_u8_mask(m))
        _save_debug_mask(os.path.join(cfg.debug_dir, "furniture_mask_union.png"), union)

    return union


# ======================================================================================
# Parancssori kipróbálás
# ======================================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Bútor-szegmentálás GroundingDINO+SAM")
    parser.add_argument("image", type=str, help="Bemeneti kép (szoba).")
    parser.add_argument("--out", type=str, default="mask_furniture.png", help="Kimeneti maszk fájl.")
    parser.add_argument("--no-dino", action="store_true", help="DINO kikapcsolása (csak teljes-képes SAM).")
    parser.add_argument("--debug-dir", type=str, default=None, help="Debug képek mentése ide.")
    parser.add_argument("--input-format", type=str, default=None, choices=["bgr","rgb"], help="Bemenet csatorna-rendje.")
    args = parser.parse_args()

    img_bgr = cv.imread(args.image, cv.IMREAD_COLOR)
    if img_bgr is None:
        raise SystemExit(f"Nem sikerült beolvasni: {args.image}")

    cfg = SamSegConfig()
    if args.no_dino:
        cfg.use_dino = False
    if args.debug_dir:
        cfg.debug_dir = args.debug_dir
    if args.input_format:
        cfg.input_format = args.input_format.lower()

    mask = run_sam_segmentation(img_bgr, cfg)
    cv.imwrite(args.out, mask)
    print(f"Elkészült: {args.out}")

