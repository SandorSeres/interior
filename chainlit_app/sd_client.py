# File: chainlit_app/sd_client.py
import os
import io
import base64
import requests
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image

# ──────────────────────────────────────────────────────────────────────────────
# Beállítások
# ──────────────────────────────────────────────────────────────────────────────
SD_API_URL = os.getenv("SD_API_URL", "http://localhost:7860")
DEFAULT_OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
MAX_SIDE = int(os.getenv("IMG_MAX_SIDE", "1280"))  # img2img input downscale

# ──────────────────────────────────────────────────────────────────────────────
# Segédek
# ──────────────────────────────────────────────────────────────────────────────
def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _slug(s: str) -> str:
    s = (s or "").strip()
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in s)[:64]

def _b64_to_bytes(s: str) -> bytes:
    # A1111 gyakran "data:image/png;base64,...." prefixet ad
    if "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s)

def _downscale_if_needed(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img

def _image_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ──────────────────────────────────────────────────────────────────────────────
# TXT2IMG vagy IMG2IMG (init képpel)
# ──────────────────────────────────────────────────────────────────────────────
def generate_image(
    prompt: str,
    style: str = "default",
    out_dir: Optional[str] = None,
    steps: int = 30,
    cfg_scale: float = 7.0,
    seed: int = -1,
    sampler_name: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    negative_prompt: Optional[str] = None,
    timeout: int = 180,
    *,
    init_image_path: Optional[str] = None,          # <-- ha megadod: IMG2IMG mód
    denoising_strength: float = 0.55,               # csak IMG2IMG-hez
) -> str:
    """
    Kép generálása A1111-gyel.
    - Ha init_image_path meg van adva: IMG2IMG (a megadott képet alapul véve).
    - Ha nincs: TXT2IMG.
    A fájlt elmenti a megadott out_dir-be (ha nincs, DEFAULT_OUTPUT_DIR).
    Visszatér: a létrehozott PNG abszolút útvonala (str).
    """
    out_root = Path(out_dir) if out_dir else Path(DEFAULT_OUTPUT_DIR)
    _ensure_dir(out_root)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{_slug(style)}_{ts}.png"
    out_path = out_root / fname

    # Közös payload részek
    common = {
        "prompt": prompt,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "batch_size": 1,
        "n_iter": 1,
    }
    if sampler_name:
        common["sampler_name"] = sampler_name
    if negative_prompt:
        common["negative_prompt"] = negative_prompt

    if init_image_path:
        # -------- IMG2IMG --------
        base = Image.open(init_image_path).convert("RGB")
        base = _downscale_if_needed(base, MAX_SIDE)

        w, h = base.size
        if width:
            w = int(width)
        if height:
            h = int(height)
        # ha width/height eltérne a base-tól, az A1111 skáláz
        init_b64 = _image_to_b64_png(base)

        payload = {
            **common,
            "width": w,
            "height": h,
            "init_images": [init_b64],
            "denoising_strength": float(denoising_strength),
            # tetszés szerint még:
            # "resize_mode": 0,  # Just resize
            # "inpaint_full_res": False,
        }

        resp = requests.post(f"{SD_API_URL}/sdapi/v1/img2img", json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

    else:
        # -------- TXT2IMG --------
        if width:
            common["width"] = int(width)
        if height:
            common["height"] = int(height)

        resp = requests.post(f"{SD_API_URL}/sdapi/v1/txt2img", json=common, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

    if not data.get("images"):
        raise RuntimeError("Stable Diffusion nem adott vissza képet (images üres).")

    img_bytes = _b64_to_bytes(data["images"][0])
    _ensure_dir(out_path.parent)
    with open(out_path, "wb") as f:
        f.write(img_bytes)

    return str(out_path.resolve())

# ──────────────────────────────────────────────────────────────────────────────
# IMG2IMG – Inpainting (bútor-eltávolítás)
# ──────────────────────────────────────────────────────────────────────────────
def remove_furniture_with_inpainting(
    input_path: str = "input.jpg",
    mask_path: str = "mask.png",
    result_path: str = "result.png",
    timeout: int = 180,
) -> str:
    """
    Inpainting a maszkolt bútorokra. VRAM-barát beállításokkal.
    - Az input képet MAX_SIDE hosszabb oldalra kicsinyíti.
    - A maszkot az input méretére igazítja.
    - Kétkörös inpainting: agresszív törlés + finom simítás.
    """
    # 1) Képek beolvasása + downscale
    inp = Image.open(input_path).convert("RGB")
    inp = _downscale_if_needed(inp, MAX_SIDE)

    msk = Image.open(mask_path).convert("L")
    if msk.size != inp.size:
        msk = msk.resize(inp.size, Image.NEAREST)
    w, h = inp.size

    # 2) PNG → base64
    buf_in, buf_m = io.BytesIO(), io.BytesIO()
    inp.save(buf_in, format="PNG")
    msk.save(buf_m, format="PNG")
    init_image = base64.b64encode(buf_in.getvalue()).decode("utf-8")
    mask_image = base64.b64encode(buf_m.getvalue()).decode("utf-8")

    # --- 1. kör: agresszív törlés (latent noise) ---
    payload1 = {
        "prompt": "empty room, clean walls and floor, windows, glass door, seamless baseboards, natural lighting, no objects",
        "negative_prompt": "books, book shelf, pillows, flowers, pots, paintings, furniture, sofa, chair, table, bed, lamp, standing lamp, cabinet, shelf, tv, rug, clutter, objects, artifacts, shadows, reflections",
        "seed": -1,
        "sampler_name": "DPM++ 2M Karras",
        "steps": 30,
        "cfg_scale": 6,
        "denoising_strength": 0.75,
        "init_images": [init_image],
        "mask": mask_image,
        "width": w,
        "height": h,
        "inpainting_fill": 3,              # FILL
        "inpaint_full_res": True,
        "inpaint_full_res_padding": 80,    # 64–96 jó
        "inpainting_mask_invert": 0,
        "inpainting_area": "only_masked",
        "mask_blur": 8,
        "include_init_images": False,
        "resize_mode": 0,
        "batch_size": 1,
        "n_iter": 1,
        "initial_noise_multiplier": 1.3
    }

    r1 = requests.post(f"{SD_API_URL}/sdapi/v1/img2img", json=payload1, timeout=timeout)
    r1.raise_for_status()
    data1 = r1.json()
    if not data1.get("images"):
        raise RuntimeError("Inpainting (1. kör) nem adott vissza képet.")
    stage1_png = _b64_to_bytes(data1["images"][0])

    # --- 2. kör: finom simítás ---
    payload2 = {
        "prompt": "empty room, clean walls and floor, windows, glass door, seamless baseboards, natural lighting, no objects",
        "negative_prompt": "furniture, clutter, artifacts",
        "seed": -1,
        "sampler_name": "DPM++ 2M Karras",
        "steps": 22,
        "cfg_scale": 5.5,
        "denoising_strength": 0.5,
        "init_images": [base64.b64encode(stage1_png).decode("utf-8")],
        "mask": mask_image,
        "width": w,
        "height": h,
        "inpainting_fill": 3,
        "inpaint_full_res": True,
        "inpaint_full_res_padding": 64,
        "inpainting_mask_invert": 0,
        "inpainting_area": "only_masked",
        "mask_blur": 8,
        "include_init_images": False,
        "resize_mode": 0,
        "batch_size": 1,
        "n_iter": 1
    }

    r2 = requests.post(f"{SD_API_URL}/sdapi/v1/img2img", json=payload2, timeout=timeout)
    r2.raise_for_status()
    data2 = r2.json()
    if not data2.get("images"):
        raise RuntimeError("Inpainting (2. kör) nem adott vissza képet.")
    final_png = _b64_to_bytes(data2["images"][0])

    out_path = Path(result_path)
    _ensure_dir(out_path.parent)
    with open(out_path, "wb") as f:
        f.write(final_png)

    return str(out_path.resolve())

