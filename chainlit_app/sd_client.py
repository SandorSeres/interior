# File: sd_client.py
import os
import io
import base64
import requests
from datetime import datetime
from typing import Optional
from PIL import Image

# Stable Diffusion API
SD_API_URL = os.getenv("SD_API_URL", "http://localhost:7860")

# Alapértelmezett output mappa (ha a hívó nem ad session-specifikusat)
DEFAULT_OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")

# Maximális hosszabb oldal a RAM/VRAM kímélésére
MAX_SIDE = int(os.getenv("IMG_MAX_SIDE", "1280"))  # ha még OOM, tedd 1024-re

def _ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)

def _downscale_if_needed(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img

def _decode_image_field(img_b64: str) -> bytes:
    # A1111 néha "data:image/png;base64,..." prefixet ad
    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]
    return base64.b64decode(img_b64)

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
) -> str:
    """
    TXT2IMG hívás A1111-hez.
    - out_dir: ha megadod (pl. session outputs/), oda menti a képet; különben DEFAULT_OUTPUT_DIR-be.
    - visszatér: a létrehozott kép abszolút/elérési útvonala (amit mentettünk).
    """
    out_dir = out_dir or DEFAULT_OUTPUT_DIR
    _ensure_dir(out_dir)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{style.replace(' ', '_').lower()}_{ts}.png"
    out_path = os.path.join(out_dir, filename)

    payload = {
        "prompt": prompt,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "batch_size": 1,
        "n_iter": 1,
    }
    if sampler_name:
        payload["sampler_name"] = sampler_name
    if width:
        payload["width"] = width
    if height:
        payload["height"] = height
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt

    r = requests.post(f"{SD_API_URL}/sdapi/v1/txt2img", json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()

    if not data.get("images"):
        raise RuntimeError("SD TXT2IMG: üres válasz, nincs 'images' mező.")

    img_bytes = _decode_image_field(data["images"][0])

    with open(out_path, "wb") as f:
        f.write(img_bytes)

    return out_path

def _get_a1111_options(timeout: int = 30) -> dict:
    try:
        r = requests.get(f"{SD_API_URL}/sdapi/v1/options", timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}

def remove_furniture_with_inpainting(
    input_path: str,
    mask_path: str,
    result_path: str,
    timeout: int = 180,
) -> str:
    """
    Inpainting a maszkolt bútorokra A1111 IMG2IMG-gel, 2 lépésben (agresszív törlés + finom simítás).
    - input_path: szoba kép (RGB)
    - mask_path: fehér=eltávolítandó (L/8-bit)
    - result_path: IDE mentjük az eredményt (SESSION-OUT útvonal!)
    """
    # 1) Képek beolvasása és downscale
    inp = Image.open(input_path).convert("RGB")
    inp = _downscale_if_needed(inp, MAX_SIDE)

    msk = Image.open(mask_path).convert("L")
    if msk.size != inp.size:
        msk = msk.resize(inp.size, Image.NEAREST)

    w, h = inp.size

    # PNG-k kódolása base64-be
    buf_in, buf_m = io.BytesIO(), io.BytesIO()
    inp.save(buf_in, format="PNG")
    msk.save(buf_m, format="PNG")
    init_image = base64.b64encode(buf_in.getvalue()).decode("utf-8")
    mask_image = base64.b64encode(buf_m.getvalue()).decode("utf-8")

    # --- 1. kör: agresszívebb törlés ---
    payload1 = {
        "prompt": (
            "empty room, clean walls and floor, windows, glass door, seamless baseboards, "
            "natural lighting, no objects"
        ),
        "negative_prompt": (
            "books, bookshelf, pillows, flowers, pots, paintings, furniture, sofa, chair, table, "
            "bed, lamp, cabinet, shelf, tv, rug, clutter, objects, artifacts, shadows, reflections"
        ),
        "seed": -1,
        "sampler_name": "DPM++ 2M Karras",
        "steps": 30,
        "cfg_scale": 6,
        "denoising_strength": 0.75,
        "init_images": [init_image],
        "mask": mask_image,
        "width": w,
        "height": h,
        "inpainting_fill": 3,              # fill
        "inpaint_full_res": True,
        "inpaint_full_res_padding": 80,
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
        raise RuntimeError("SD IMG2IMG(1): üres válasz, nincs 'images'.")

    stage1_png = _decode_image_field(data1["images"][0])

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
        raise RuntimeError("SD IMG2IMG(2): üres válasz, nincs 'images'.")

    final_png = _decode_image_field(data2["images"][0])

    # Mentés: PONT oda, amit a hívó kért (session-útvonal)
    out_dir = os.path.dirname(result_path)
    _ensure_dir(out_dir)
    with open(result_path, "wb") as f:
        f.write(final_png)

    return result_path

