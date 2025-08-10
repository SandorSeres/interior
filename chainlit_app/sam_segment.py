# File: sam_segment.py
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
    min_area=5000,
    max_area_ratio=0.42,
    border_touch_ratio=0.015,
    dilate_px=12,
    max_side=1280,
    force_cpu_for_sam=False,
    return_to_original_size=True,  # ÚJ: a maszkot visszaskálázzuk az eredeti képméretre
):
    """
    Képszegmentáció SAM-mel. A visszatérő maszk megegyezik az eredeti kép méretével,
    ha return_to_original_size=True (alapértelmezett).
    """
    # Biztosítsuk a checkpointot és a kimeneti könyvtárat
    checkpoint_path = ensure_sam_checkpoint(checkpoint_path)
    out_dir = os.path.dirname(mask_output) or "."
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Nem található vagy nem olvasható kép: {image_path}")

    # Eredeti kép és méret
    pil_img_orig = Image.open(image_path).convert("RGB")
    w0, h0 = pil_img_orig.size

    # Opcionális downscale a gyorsabb futásért
    pil_img = pil_img_orig
    scale = 1.0
    if max_side and max(w0, h0) > max_side:
        scale = max_side / max(w0, h0)
        new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
        pil_img = pil_img_orig.resize((new_w, new_h), Image.LANCZOS)

    img = np.array(pil_img)
    h, w = img.shape[:2]
    img_area = h * w

    # Eszköz kiválasztása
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

    def touches_border(mask_bin: np.ndarray) -> bool:
        top    = mask_bin[0, :].sum() / 255
        bottom = mask_bin[-1, :].sum() / 255
        left   = mask_bin[:, 0].sum() / 255
        right  = mask_bin[:, -1].sum() / 255
        perim_white = (top + bottom + left + right)
        perim_len = (w + w + h + h)
        return (perim_white / max(perim_len, 1)) > border_touch_ratio

    for m in masks:
        seg = (m["segmentation"].astype(np.uint8) * 255)
        area = int(seg.sum() // 255)
        if area < min_area:
            continue
        if area > img_area * max_area_ratio:
            continue
        if touches_border(seg):
            continue
        ys, xs = np.where(seg)
        centroid_y = ys.mean() if ys.size else 0
        # (Megjegyzés: a komment legyen szinkronban a kóddal)
        if centroid_y < h * 0.10 or centroid_y > h * 0.97:
            continue
        final = cv2.bitwise_or(final, seg)

    # Fallback: ha üres, vegyük a legnagyobb ~5 maszkot
    if final.max() == 0 and len(masks) > 0:
        masks_sorted = sorted(masks, key=lambda m: m.get("area", 0), reverse=True)[:5]
        for m in masks_sorted:
            final = cv2.bitwise_or(final, (m["segmentation"].astype(np.uint8) * 255))

    # Enyhe dilatálás
    if dilate_px and dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        final = cv2.dilate(final, k, iterations=1)

    # !!! VISSZASKÁLÁZÁS az eredeti méretre, ha kellett a downscale
    if return_to_original_size and scale != 1.0:
        final = cv2.resize(final, (w0, h0), interpolation=cv2.INTER_NEAREST)

    Image.fromarray(final).save(mask_output)
    print(f"✅ Maszk mentve: {mask_output} (size={Image.open(mask_output).size})")

    # GPU memória ürítése, ha kell
    if use_cuda:
        del sam
        torch.cuda.empty_cache()
    else:
        del sam

    return mask_output

