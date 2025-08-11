# File: chainlit_app/sam_segment.py
import os
import urllib.request
import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth"
DEFAULT_CKPT = os.getenv("SAM_CHECKPOINT", "/app/models/sam/sam_vit_l_0b3195.pth")

def ensure_sam_checkpoint(path=DEFAULT_CKPT, url=SAM_URL):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print(f"[SAM] Checkpoint hiányzik, letöltöm: {url} -> {path}")
        urllib.request.urlretrieve(url, path)
    return path

def run_sam_segmentation(
    image_path="input.jpg",
    mask_output="mask.png",
    model_type="vit_l",
    checkpoint_path=DEFAULT_CKPT,

    # ── Fő szűrési paraméterek (bútor vs. ajtó/ablak) ─────────────────────────
    min_area=5000,                 # túl kicsi foltok kizárása (px)
    max_area_ratio=0.42,           # túl nagy (összeolvadt) területek kizárása (kép %)
    centroid_y_min_ratio=0.35,     # csak az alsó zónában levő maszkok (35%..98%)
    centroid_y_max_ratio=0.98,
    border_touch_ratio=0.015,      # szélsáv érintés mértéke (felső/oldalak – lásd lent)
    border_margin_ratio=0.02,      # bbox ne legyen túl közel a felső/oldalsó szélekhez
    max_box_aspect=4.0,            # nagyon hosszúkás téglalap (ajtó/ablak) kizárása
    max_box_fill_for_rect=0.70,    # ha a maszk a bbox >70%-át kitölti és téglalapszerű → kizárjuk

    # Morfológia
    dilate_px=12,                  # enyhe dilatálás, hogy legyen átfedés
    max_side=1280,                 # gyorsítás kedvéért opcionális downscale

    # Egyéb
    force_cpu_for_sam=False,
    return_to_original_size=True,
    debug_vis=False,               # elfogadott/elutasított bbox-ok kirajzolása
):
    """
    SAM-alapú bútor-maszk készítése, ajtók/ablakok erősebb kiszűrésével.
    A maszk az eredeti képméretre lesz visszaskálázva (ha return_to_original_size=True).
    """

    # ── Előkészítés
    checkpoint_path = ensure_sam_checkpoint(checkpoint_path)
    out_dir = os.path.dirname(mask_output) or "."
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Nem található vagy nem olvasható kép: {image_path}")

    pil_img_orig = Image.open(image_path).convert("RGB")
    w0, h0 = pil_img_orig.size

    # Opcionális downscale
    scale = 1.0
    pil_img = pil_img_orig
    if max_side and max(w0, h0) > max_side:
        scale = max_side / max(w0, h0)
        new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
        pil_img = pil_img_orig.resize((new_w, new_h), Image.LANCZOS)

    img = np.array(pil_img)
    h, w = img.shape[:2]
    img_area = h * w

    # ── Eszköz
    use_cuda = (torch.cuda.is_available() and not force_cpu_for_sam)
    device = torch.device("cuda" if use_cuda else "cpu")

    sam = sam_model_registry[model_type](checkpoint=checkpoint_path).to(device)
    sam.eval()

    gen = SamAutomaticMaskGenerator(
        sam,
        points_per_side=24,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.87,
        min_mask_region_area=2500
    )

    with torch.inference_mode():
        masks = gen.generate(img)

    final = np.zeros((h, w), dtype=np.uint8)

    # ── Segédfüggvények (heurisztikák) ────────────────────────────────────────
    def touches_top_or_sides(mask_bin: np.ndarray) -> bool:
        """Igaz, ha a maszk a FELSŐ vagy OLDALSÓ széleket érinti jelentősen (az alsó nem számít)."""
        top = mask_bin[0, :].sum() / 255
        bottom = mask_bin[-1, :].sum() / 255
        left = mask_bin[:, 0].sum() / 255
        right = mask_bin[:, -1].sum() / 255
        perim_len = (w + w + h + h)
        # relatív arány a teljes peremhez képest
        top_r = top / max(w, 1)
        left_r = left / max(h, 1)
        right_r = right / max(h, 1)
        # csak top/left/right számít, bottom NEM
        return (top_r > border_touch_ratio) or (left_r > border_touch_ratio) or (right_r > border_touch_ratio)

    def near_top_or_sides(bx, by, bw, bh) -> bool:
        """Bbox túl közel van a felső/oldalsó szélekhez (alsót engedjük)."""
        m = int(round(min(w, h) * border_margin_ratio))
        too_left = bx <= m
        too_right = (bx + bw) >= (w - m)
        too_top = by <= m
        return (too_left or too_right or too_top)

    def compute_features(seg_bin: np.ndarray):
        """Kiszámol pár jellemzőt a szűréshez."""
        ys, xs = np.where(seg_bin > 0)
        if ys.size == 0:
            return None
        area = ys.size
        by, bx, bh, bw = cv2.boundingRect(np.column_stack([xs, ys]))
        # megjegyzés: cv2.boundingRect pont (x, y, w, h) - itt (bx, by, bw, bh)
        cx = xs.mean()
        cy = ys.mean()
        rect_area = max(bw * bh, 1)
        box_fill = float(area) / float(rect_area)    # mennyire “tele” a bbox
        aspect = max(bw / max(bh, 1), bh / max(bw, 1))  # mennyire hosszúkás
        return {
            "area": area,
            "bbox": (bx, by, bw, bh),
            "centroid": (cx, cy),
            "box_fill": box_fill,
            "aspect": aspect,
        }

    # Debug viz
    dbg = None
    if debug_vis:
        dbg = img.copy()

    accepted, rejected = 0, 0

    for m in masks:
        seg = (m["segmentation"].astype(np.uint8) * 255)
        feats = compute_features(seg)
        if feats is None:
            rejected += 1
            continue

        area = feats["area"]
        (bx, by, bw, bh) = feats["bbox"]
        (cx, cy) = feats["centroid"]
        box_fill = feats["box_fill"]
        aspect = feats["aspect"]

        # Alap szűrések
        if area < min_area:
            reason = "min_area"
            bad = True
        elif area > img_area * max_area_ratio:
            reason = "max_area"
            bad = True
        elif touches_top_or_sides(seg):
            reason = "touch_top/side"
            bad = True
        elif near_top_or_sides(bx, by, bw, bh):
            reason = "near_top/side"
            bad = True
        else:
            bad = False
            reason = ""

        # Alsó zóna (bútorok jellemzően nem a plafon közelében vannak)
        if not bad:
            if not (h * centroid_y_min_ratio <= cy <= h * centroid_y_max_ratio):
                bad = True
                reason = "centroid_y_out"

        # Téglalap-szerű, nagyon “szabályos” foltok kizárása (ajtó/ablak tipikus)
        if not bad:
            if aspect >= max_box_aspect and box_fill >= 0.55:
                bad = True
                reason = "extreme_aspect_rect"
            elif box_fill >= max_box_fill_for_rect and aspect >= 2.2:
                bad = True
                reason = "high_fill_rect"

        if bad:
            rejected += 1
            if dbg is not None:
                cv2.rectangle(dbg, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
                cv2.putText(dbg, reason, (bx, max(15, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
            continue

        accepted += 1
        final = cv2.bitwise_or(final, seg)
        if dbg is not None:
            cv2.rectangle(dbg, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)

    # Fallback: ha üres, próbáljuk a legnagyobbakat szigorított ajtó/ablak-szűréssel
    if final.max() == 0 and len(masks) > 0:
        masks_sorted = sorted(masks, key=lambda mm: mm.get("area", 0), reverse=True)
        for m in masks_sorted:
            seg = (m["segmentation"].astype(np.uint8) * 255)
            feats = compute_features(seg)
            if feats is None:
                continue
            area = feats["area"]
            (bx, by, bw, bh) = feats["bbox"]
            (cx, cy) = feats["centroid"]
            box_fill = feats["box_fill"]
            aspect = feats["aspect"]

            if area < min_area or area > img_area * max_area_ratio:
                continue
            if touches_top_or_sides(seg) or near_top_or_sides(bx, by, bw, bh):
                continue
            if not (h * centroid_y_min_ratio <= cy <= h * centroid_y_max_ratio):
                continue
            if aspect >= max_box_aspect or (box_fill >= max_box_fill_for_rect and aspect >= 2.2):
                continue

            final = cv2.bitwise_or(final, seg)
            if dbg is not None:
                cv2.rectangle(dbg, (bx, by), (bx + bw, by + bh), (0, 200, 0), 2)
            # elég 3–5 elem
            if cv2.countNonZero(final) > 0:
                break

    # Enyhe dilatálás
    if dilate_px and dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        final = cv2.dilate(final, k, iterations=1)

    # Visszaskálázás eredeti méretre
    if return_to_original_size and scale != 1.0:
        final = cv2.resize(final, (w0, h0), interpolation=cv2.INTER_NEAREST)

    Image.fromarray(final).save(mask_output)
    print(f"✅ Maszk mentve: {mask_output} ({Image.open(mask_output).size}), accepted={accepted}, rejected={rejected}")

    # Debug vizualizáció
    if debug_vis:
        vis = img.copy()
        if scale != 1.0:
            vis = cv2.resize(vis, (w0, h0), interpolation=cv2.INTER_LINEAR)
        overlay = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        # csak a bbox-okat rajzoltuk, a final maszkot is ráteheted:
        final_vis = cv2.cvtColor(final, cv2.COLOR_GRAY2BGR)
        combo = cv2.addWeighted(overlay, 0.75, final_vis, 0.25, 0)
        dbg_out = os.path.join(os.path.dirname(mask_output) or ".", "mask_debug.png")
        cv2.imwrite(dbg_out, combo)
        print(f"🖼️ Debug viz mentve: {dbg_out}")

    # GPU memória ürítése
    if use_cuda:
        del sam
        torch.cuda.empty_cache()
    else:
        del sam

    return mask_output

