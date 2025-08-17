# File: chainlit_app/sd_client.py
# --------------------------------------------------------------------------------------------------
# Stable Diffusion (Automatic1111 WebUI) kliens képgeneráláshoz, inpaintinghez és „maskless clean”-hez
# Szobaképek bútormentesítésére optimalizálva.
#
# Fő funkcionalitás:
#   - generate_image(): TXT2IMG / IMG2IMG
#   - remove_furniture_with_inpainting(): kétkörös inpaint (SDXL-re hangolható)
#   - refine_room_surfaces(): finom, egész képes simítás (img2img)
#   - clean_room_prompt_only(): maszk nélküli „szoba kiürítés” (img2img), ControlNet canny/depth fallback
#   - compose_with_furniture(): bútorok visszahelyezése (rétegezve), opcionális háttérelvétellel (rembg)
#   - make_rembg_foreground_mask(): előtér (bútor) maszk készítése REMBG-vel
#   - and_masks(): két bináris maszk logikai ÉS-e
#
# Javítások a korábbi verzióhoz:
#   - SD modell beállítás/ellenőrzés (SD_MODEL env)
#   - Egységes hibakezelés _post_json()-nal (szerver hibaüzenet megjelenítése)
#   - 8-cal osztható méretekre igazítás (A1111 barát)
#   - Kétkörös inpaint paraméterek környezeti változókkal finomíthatók (INP_* env)
#   - ControlNet canny/depth fallback (modelnév env-ből + ismert fallback lista)
#   - REMBG byte-alapú hívása és morfológiai utómunka (dilate/blur)
#   - MAX_SIDE alapértelmezés 1280 (VRAM-barát), de emelhető
# --------------------------------------------------------------------------------------------------

import os
import io
import base64
import requests
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

from PIL import Image
import numpy as np
import cv2

# ──────────────────────────────────────────────────────────────────────────────
# Beállítások
# ──────────────────────────────────────────────────────────────────────────────
SD_API_URL = os.getenv("SD_API_URL", "http://localhost:7860")
DEFAULT_OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
MAX_SIDE = int(os.getenv("IMG_MAX_SIDE", "1280"))  # img2img input downscale

# SD modell (opcionális): ha megadod, megpróbáljuk átállítani induláskor
SD_MODEL = os.getenv("SD_MODEL", "").strip()

# ControlNet modellek
CONTROLNET_CANNY_MODEL = os.getenv("CONTROLNET_CANNY_MODEL", "control_sd15_canny")
CONTROLNET_CANNY_FALLBACKS = [
    "control_v11p_sd15_canny",
    "control_v11f1p_sd15_canny",
]
CONTROLNET_DEPTH_MODEL = os.getenv("CONTROLNET_DEPTH_MODEL", "control_sd15_depth")

# ──────────────────────────────────────────────────────────────────────────────
# Segédek
# ──────────────────────────────────────────────────────────────────────────────
def _ensure_dir(path: str | Path) -> Path:
    """Könyvtár biztosítása."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _slug(s: str) -> str:
    """Egyszerű fájlnév-barát slug."""
    s = (s or "").strip()
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in s)[:64]

def _b64_to_bytes(s: str) -> bytes:
    """data:image/png;base64,.... → bytes"""
    if "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s)

def _downscale_if_needed(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """Ha nagy a kép, a hosszabb oldalt max_side-ra skálázza (aránytartással)."""
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img

def _image_to_b64_png(img: Image.Image) -> str:
    """PIL.Image → base64 PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def _save_bytes_to_png(data: bytes, path: str | Path) -> str:
    out_path = Path(path)
    _ensure_dir(out_path.parent)
    with open(out_path, "wb") as f:
        f.write(data)
    return str(out_path.resolve())

def _nearest_multiple_of_8(x: int) -> int:
    """A1111 szereti a 8-cal osztható szélességet/magasságot."""
    return max(64, (x // 8) * 8)

def _post_json(url: str, payload: dict, timeout: int) -> requests.Response:
    """POST JSON egységes hibakezeléssel: szerver hibaüzenet visszaadásával."""
    r = requests.post(url, json=payload, timeout=timeout)
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        detail = ""
        try:
            detail = r.text
        except Exception:
            pass
        raise requests.HTTPError(f"{e} | server says: {detail}") from None
    return r

def _set_sd_model_if_needed(model_name: str, timeout: int = 60) -> None:
    """SD modell átállítása, ha van megadott modellnév (SD_MODEL)."""
    if not model_name:
        return
    try:
        _post_json(f"{SD_API_URL}/sdapi/v1/options", {"sd_model_checkpoint": model_name}, timeout)
    except Exception as e:
        # Nem kritikus – ha nem sikerül váltani, a jelenlegi modellen futunk.
        print(f"[sd_client] Figyelmeztetés: sd_model_checkpoint állítása sikertelen: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# Opcionális: háttér eltávolítás bútorképeknél (ha van rembg)
# ──────────────────────────────────────────────────────────────────────────────
def _try_remove_bg(img: Image.Image) -> Image.Image:
    """
    Háttér eltávolítása rembg-gel. Mindenképp bytes-t adunk a remove()-nak,
    és bytes-ból olvasunk vissza, így elkerülhető a PIL/Image vs bytes keveredés.
    """
    try:
        from rembg import remove
        buf = io.BytesIO()
        img.convert("RGBA").save(buf, format="PNG")
        input_bytes = buf.getvalue()             # <-- bytes
        out_bytes = remove(input_bytes)          # <-- bytes a biztos
        return Image.open(io.BytesIO(out_bytes)).convert("RGBA")
    except Exception:
        return img.convert("RGBA")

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
    _set_sd_model_if_needed(SD_MODEL, timeout=timeout)

    out_root = Path(out_dir) if out_dir else Path(DEFAULT_OUTPUT_DIR)
    _ensure_dir(out_root)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{_slug(style)}_{ts}.png"
    out_path = out_root / fname

    # Közös payload részek
    common: Dict[str, Any] = {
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
        w = _nearest_multiple_of_8(w)
        h = _nearest_multiple_of_8(h)
        init_b64 = _image_to_b64_png(base)

        payload = {
            **common,
            "width": w,
            "height": h,
            "init_images": [init_b64],
            "denoising_strength": float(denoising_strength),
            # "resize_mode": 0,  # Just resize
        }

        r = _post_json(f"{SD_API_URL}/sdapi/v1/img2img", payload, timeout)
        data = r.json()

    else:
        # -------- TXT2IMG --------
        if width:
            common["width"] = int(width)
        if height:
            common["height"] = int(height)

        r = _post_json(f"{SD_API_URL}/sdapi/v1/txt2img", common, timeout)
        data = r.json()

    if not data.get("images"):
        raise RuntimeError("Stable Diffusion nem adott vissza képet (images üres).")

    img_bytes = _b64_to_bytes(data["images"][0])
    return _save_bytes_to_png(img_bytes, out_path)

# ──────────────────────────────────────────────────────────────────────────────
# IMG2IMG – Inpainting (bútor-eltávolítás) – kétkörös, SDXL-re hangolható
# ──────────────────────────────────────────────────────────────────────────────
def remove_furniture_with_inpainting(
    input_path: str = "input.jpg",
    mask_path: str = "mask.png",
    result_path: str = "result.png",
    timeout: int = 180,
) -> str:
    """
    Inpainting a maszkolt bútorokra (kétkörös).
    - Az input képet MAX_SIDE hosszabb oldalra kicsinyíti, majd 8-cal osztható méretre igazítja.
    - A maszkot az input méretére igazítja.
    - Kétkörös inpainting: agresszív törlés + finom simítás.
    Környezeti változókkal hangolható (SDXL-hez javasolt):
      INP_STEPS1(30) INP_DEN1(0.75) INP_CFG1(6.0)  INP_MASK_BLUR1(8)  INP_PADDING1(80)
      INP_STEPS2(22) INP_DEN2(0.50) INP_CFG2(5.5)  INP_MASK_BLUR2(8)  INP_PADDING2(64)
    """
    _set_sd_model_if_needed(SD_MODEL, timeout=timeout)

    # 0) Paraméterek (env-ből állíthatók)
    steps1 = int(os.getenv("INP_STEPS1", "30"))
    den1   = float(os.getenv("INP_DEN1", "0.75"))
    cfg1   = float(os.getenv("INP_CFG1", "6.0"))
    blur1  = int(os.getenv("INP_MASK_BLUR1", "8"))
    pad1   = int(os.getenv("INP_PADDING1", "80"))

    steps2 = int(os.getenv("INP_STEPS2", "22"))
    den2   = float(os.getenv("INP_DEN2", "0.50"))
    cfg2   = float(os.getenv("INP_CFG2", "5.5"))
    blur2  = int(os.getenv("INP_MASK_BLUR2", "8"))
    pad2   = int(os.getenv("INP_PADDING2", "64"))

    # 1) Képek beolvasása + downscale + 8-as rács
    inp = Image.open(input_path).convert("RGB")
    inp = _downscale_if_needed(inp, MAX_SIDE)
    w0, h0 = inp.size
    w = _nearest_multiple_of_8(w0)
    h = _nearest_multiple_of_8(h0)
    if (w, h) != (w0, h0):
        inp = inp.resize((w, h), Image.LANCZOS)

    msk = Image.open(mask_path).convert("L")
    if msk.size != inp.size:
        msk = msk.resize(inp.size, Image.NEAREST)

    # 2) PNG → base64
    init_b64 = _image_to_b64_png(inp)
    mask_b64 = _image_to_b64_png(msk)

    # Közös promptok
    prompt = "empty room, clean walls and floor, windows, glass door, seamless baseboards, natural lighting, no objects"
    negative = ("books, book shelf, pillows, flowers, pots, paintings, furniture, sofa, chair, table, bed, lamp, "
                "standing lamp, cabinet, shelf, tv, rug, clutter, objects, artifacts, shadows, reflections")

    # --- 1. kör: agresszív törlés (latent noise) ---
    payload1 = {
        "prompt": prompt,
        "negative_prompt": negative,
        "seed": -1,
        "sampler_name": "DPM++ 2M Karras",
        "steps": steps1,
        "cfg_scale": cfg1,
        "denoising_strength": den1,
        "init_images": [init_b64],
        "mask": mask_b64,
        "width": w,
        "height": h,
        "inpainting_fill": 3,              # Fill (latent noise)
        "inpaint_full_res": True,
        "inpaint_full_res_padding": pad1,
        "inpainting_mask_invert": 0,
        "inpainting_area": "only_masked",
        "mask_blur": blur1,
        "include_init_images": False,
        "resize_mode": 0,
        "batch_size": 1,
        "n_iter": 1,
        "initial_noise_multiplier": 1.3
    }

    r1 = _post_json(f"{SD_API_URL}/sdapi/v1/img2img", payload1, timeout)
    data1 = r1.json()
    if not data1.get("images"):
        raise RuntimeError("Inpainting (1. kör) nem adott vissza képet.")
    stage1_png = _b64_to_bytes(data1["images"][0])

    # --- 2. kör: finom simítás ---
    payload2 = {
        "prompt": prompt,
        "negative_prompt": negative,
        "seed": -1,
        "sampler_name": "DPM++ 2M Karras",
        "steps": steps2,
        "cfg_scale": cfg2,
        "denoising_strength": den2,
        "init_images": [base64.b64encode(stage1_png).decode("utf-8")],
        "mask": mask_b64,
        "width": w,
        "height": h,
        "inpainting_fill": 3,
        "inpaint_full_res": True,
        "inpaint_full_res_padding": pad2,
        "inpainting_mask_invert": 0,
        "inpainting_area": "only_masked",
        "mask_blur": blur2,
        "include_init_images": False,
        "resize_mode": 0,
        "batch_size": 1,
        "n_iter": 1
    }

    r2 = _post_json(f"{SD_API_URL}/sdapi/v1/img2img", payload2, timeout)
    data2 = r2.json()
    if not data2.get("images"):
        raise RuntimeError("Inpainting (2. kör) nem adott vissza képet.")
    final_png = _b64_to_bytes(data2["images"][0])

    return _save_bytes_to_png(final_png, result_path)

# ──────────────────────────────────────────────────────────────────────────────
# IMG2IMG – Felületfinomítás (fal/ablak/padló simítása a bútormentes képen)
# ──────────────────────────────────────────────────────────────────────────────
def refine_room_surfaces(
    image_path: str,
    out_path: str,
    *,
    steps: int = 22,
    cfg_scale: float = 5.5,
    denoising_strength: float = 0.30,
    sampler_name: str = "DPM++ 2M Karras",
    timeout: int = 180,
) -> str:
    """
    Szerkezeti finomítás a bútormentes szobán:
    - kis denoise, hogy a geometriát megtartsa
    - prompt a falak/padló/nyílászárók tisztítására
    - nincs maszk (teljes képre), de alacsony denoise miatt nem „szétmossa” a teret
    """
    _set_sd_model_if_needed(SD_MODEL, timeout=timeout)

    base = Image.open(image_path).convert("RGB")
    base = _downscale_if_needed(base, MAX_SIDE)
    w0, h0 = base.size
    w = _nearest_multiple_of_8(w0)
    h = _nearest_multiple_of_8(h0)
    if (w, h) != (w0, h0):
        base = base.resize((w, h), Image.LANCZOS)
    init_b64 = _image_to_b64_png(base)

    payload = {
        "prompt": (
            "clean interior surfaces, smooth painted walls, even floor texture, "
            "crisp window frames, straight lines, realistic lighting, no artifacts, no furniture"
        ),
        "negative_prompt": (
            "furniture, clutter, stains, smudges, artifacts, warped lines, blur, noise, text, watermark"
        ),
        "seed": -1,
        "sampler_name": sampler_name,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "denoising_strength": float(denoising_strength),
        "init_images": [init_b64],
        "width": w,
        "height": h,
        "batch_size": 1,
        "n_iter": 1,
    }

    r = _post_json(f"{SD_API_URL}/sdapi/v1/img2img", payload, timeout)
    data = r.json()
    if not data.get("images"):
        raise RuntimeError("Surface refinement did not return an image.")

    img_bytes = _b64_to_bytes(data["images"][0])
    return _save_bytes_to_png(img_bytes, out_path)

# ──────────────────────────────────────────────────────────────────────────────
# Bútorok rákomponálása a megtisztított szobaképre
# ──────────────────────────────────────────────────────────────────────────────
def compose_with_furniture(
    base_image_path: str,
    furniture_paths: List[str],
    placements: Optional[List[Tuple[int, int, Optional[int], Optional[int]]]] = None,
    remove_bg: bool = True,
    out_path: Optional[str] = None,
) -> str:
    """
    A tisztított szobaképre (base) ráteszi a bútorokat rétegenként, majd elmenti.
    placements: [(x, y, w, h), ...] – ha nincs megadva, középre, arányosan skálázva helyezünk.
    remove_bg: ha True és van rembg, eltávolítjuk a bútor háttérét.
    """
    base = Image.open(base_image_path).convert("RGBA")
    bw, bh = base.size
    canvas = base.copy()

    for i, p in enumerate(furniture_paths):
        if not os.path.exists(p):
            continue
        layer = Image.open(p).convert("RGBA")
        if remove_bg:
            layer = _try_remove_bg(layer)

        lw, lh = layer.size
        if placements and i < len(placements) and placements[i]:
            x, y, w, h = placements[i]
            if w and h:
                layer = layer.resize((int(w), int(h)), Image.LANCZOS)
        else:
            # automata skálázás: hosszabb oldal a szoba ~35%-a
            target_side = int(max(bw, bh) * 0.35)
            scale = target_side / max(lw, lh)
            layer = layer.resize((int(lw * scale), int(lh * scale)), Image.LANCZOS)
            x = (bw - layer.size[0]) // 2
            y = (bh - layer.size[1]) // 2

        canvas.alpha_composite(layer, dest=(int(x), int(y)))

    out_path = out_path or (str(Path(base_image_path).with_name("staged.png")))
    Image.alpha_composite(Image.new("RGBA", canvas.size, (255, 255, 255, 255)), canvas).convert("RGB").save(out_path, "PNG")
    return str(Path(out_path).resolve())

# ──────────────────────────────────────────────────────────────────────────────
# ControlNet építők + „maskless clean” (img2img) ControlNet fallbackkel
# ──────────────────────────────────────────────────────────────────────────────
def _build_controlnet_unit(input_b64: str, module: str = "canny", model: str = "control_sd15_canny",
                           weight: float = 1.0, guidance_start: float = 0.0, guidance_end: float = 1.0) -> Dict[str, Any]:
    return {
        "input_image": input_b64,
        "module": module,
        "model": model,
        "weight": weight,
        "resize_mode": 1,           # Crop and Resize
        "guidance_start": guidance_start,
        "guidance_end": guidance_end,
        "pixel_perfect": True,
    }

def clean_room_prompt_only(
    image_path: str,
    out_path: str,
    *,
    steps: int = 30,
    cfg_scale: float = 6.0,
    denoising_strength: float = 0.70,
    sampler_name: str = "DPM++ 2M Karras",
    keep_windows: bool = True,
    keep_doors: bool = True,
    use_controlnet: bool = True,
    use_canny: bool = True,
    use_depth: bool = False,           # csak ha van depth modell
    timeout: int = 180,
) -> str:
    """
    Maszk nélküli 'szoba kiürítés' img2img-gel.
    1) plain img2img (stabilitás) → ha ok, visszaadjuk az eredményt
    2) ha kérted a ControlNetet: újra futtatjuk CN-nel (canny/depth) – stabil argokkal
    """
    _set_sd_model_if_needed(SD_MODEL, timeout=timeout)

    base = Image.open(image_path).convert("RGB")
    base = _downscale_if_needed(base, MAX_SIDE)
    w0, h0 = base.size
    w = _nearest_multiple_of_8(w0)
    h = _nearest_multiple_of_8(h0)
    if (w, h) != (w0, h0):
        base = base.resize((w, h), Image.LANCZOS)

    init_b64 = _image_to_b64_png(base)

    keep_bits = []
    if keep_windows:
        keep_bits.append("windows, window frames, glass reflections")
    if keep_doors:
        keep_bits.append("doors, door frames")
    keep_text = ", ".join(keep_bits) if keep_bits else "windows, doors"

    prompt = f"empty room, clean walls and floor, {keep_text}, straight lines, realistic lighting, no objects"
    negative = (
        "furniture, sofa, chair, table, bed, cabinet, shelf, wardrobe, tv, rug, "
        "lamp, chandelier, cushion, pillow, plants, clutter, people, text, watermark, artifacts"
    )

    # 1) Plain IMG2IMG
    payload_plain = {
        "prompt": prompt,
        "negative_prompt": negative,
        "seed": -1,
        "sampler_name": sampler_name,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "denoising_strength": float(denoising_strength),
        "init_images": [init_b64],
        "width": w,
        "height": h,
        "batch_size": 1,
        "n_iter": 1,
    }

    try:
        r = _post_json(f"{SD_API_URL}/sdapi/v1/img2img", payload_plain, timeout)
        data = r.json()
        if data.get("images"):
            img_bytes = _b64_to_bytes(data["images"][0])
            return _save_bytes_to_png(img_bytes, out_path)
    except requests.HTTPError:
        if not use_controlnet:
            raise

    # 2) ControlNet próbálkozás (csak ha kérted)
    if not use_controlnet:
        raise RuntimeError("Plain img2img failed and use_controlnet=False; cannot proceed.")

    # CN unit építés – stabil mezőkkel
    def _cn_unit(model_name: str, module: str) -> Dict[str, Any]:
        return {
            "enabled": True,
            "input_image": init_b64,
            "module": module,
            "model": model_name,
            "weight": 1.0,
            "resize_mode": 1,
            "low_vram": False,
            "processor_res": 512,
            "threshold_a": 100.0,
            "threshold_b": 200.0,
            "guidance_start": 0.0,
            "guidance_end": 1.0,
            "pixel_perfect": True,
        }

    prompts = (
        "Interior design, raw photo, minimalistic living room, studio quality, "
        "30mm lens, ambient lighting, volumetric lighting, perfect window, "
        "soft natural light, textiles, pillows, elegant arrangement, clean lines"
    )
    negative_prompt = (
        "(multiple outlets:1.9), (multiple tv screens:1.9), (2 tables:1.5), "
        "(lamps:1.2), (lightbulb:1.2), (plants:1.6), carpets, "
        "bad-hands-5, ng_deepnegative_v1_75t, EasyNegative, bad_prompt_version2, "
        "bad-artist-anime, bad-artist, bad-image-v2-39000, verybadimagenegative_v1.3, "
        "duplicate, clutter, messy, crowded, tacky, kitsch, morbid, mutilated, "
        "extra fingers, mutated hands, poorly drawn hands, poorly drawn face, "
        "mutation, deformed, blurry, dehydrated, bad anatomy, bad proportions, "
        "extra limbs, cloned face, disfigured, malformed limbs, gross proportions, "
        "missing arms, missing legs, extra arms, extra legs, fused fingers, "
        "too many fingers, long neck, "
        "text, watermark, cropped, out of frame, worst quality, low quality, "
        "jpeg artifacts, ugly, distorted walls, warped geometry, "
        "ghost furniture, overlapping furniture"
    )

    # Először Canny, több lehetséges modellel
    if use_canny:
        for name in [CONTROLNET_CANNY_MODEL, *CONTROLNET_CANNY_FALLBACKS]:
            payload_cn = {
                **payload_plain,
                "alwayson_scripts": {"controlnet": {"args": [_cn_unit(name, "canny")]}}
            }
            try:
                r = _post_json(f"{SD_API_URL}/sdapi/v1/img2img", payload_cn, timeout)
                data = r.json()
                if data.get("images"):
                    img_bytes = _b64_to_bytes(data["images"][0])
                    return _save_bytes_to_png(img_bytes, out_path)
            except requests.HTTPError:
                continue

    # Depth fallback (ha van modelled és be van állítva)
    if use_depth:
        payload_cn = {
            **payload_plain,
            "alwayson_scripts": {"controlnet": {"args": [_cn_unit(CONTROLNET_DEPTH_MODEL, "depth")]}}
        }
        try:
            r = _post_json(f"{SD_API_URL}/sdapi/v1/img2img", payload_cn, timeout)
            data = r.json()
            if data.get("images"):
                img_bytes = _b64_to_bytes(data["images"][0])
                return _save_bytes_to_png(img_bytes, out_path)
        except requests.HTTPError:
            pass

    # Ha idáig jutottunk, sem a plain, sem a CN nem ment
    raise RuntimeError("Maskless clean: plain img2img and ControlNet attempts failed. "
                       "Check model names and ControlNet installation.")

# ──────────────────────────────────────────────────────────────────────────────
# Maszk-segédek: REMBG foreground + maszk AND
# ──────────────────────────────────────────────────────────────────────────────
def make_rembg_foreground_mask(
    image_path: str,
    out_mask_path: str,
    threshold: float = 0.6,   # 0..1: min. előtér-valószínűség
    dilate_px: int = 8,       # kontúr-növelés (kitöltés)
    blur_px: int = 3,         # simítás
) -> str:
    """
    REMBG-vel előtér (bútor) maszk készítése.
    - remove() bemenet: bytes
    - kimenetből az alfa csatornát vesszük (255 = előtér)
    - küszöbölés + morfológia (dilate + blur)
    """
    from rembg import remove
    import numpy as np
    import cv2

    # 1) Bemenet bytes-ként a remove-hoz
    im = Image.open(image_path).convert("RGBA")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    input_bytes = buf.getvalue()

    out_bytes = remove(input_bytes)  # mindig bytes-szal dolgozunk
    out_img = Image.open(io.BytesIO(out_bytes)).convert("RGBA")

    # 2) Alfa → maszk
    alpha = np.array(out_img.split()[-1])  # 0..255
    thr = int(max(0.0, min(1.0, threshold)) * 255)
    mask = (alpha >= thr).astype("uint8") * 255

    # 3) Morfológia
    if dilate_px and dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        mask = cv2.dilate(mask, k, iterations=1)

    if blur_px and blur_px > 0:
        k = max(1, (blur_px // 2) * 2 + 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    # 4) Mentés
    out_p = Path(out_mask_path)
    _ensure_dir(out_p.parent)
    cv2.imwrite(str(out_p), mask)
    # Várunk amíg biztosan ott lesz
    for i in range(5):
        if os.path.exists(str(out_p)):
            break
        time.sleep(0.2)
    else:
        raise FileNotFoundError(f"mask nem található mentés után sem: {str(out_p)}")
    return str(out_p.resolve())

def and_masks(
    mask_a_path: str,  # pl. SAM maszk (255=eltávolítandó)
    mask_b_path: str,  # pl. REMBG bútor-maszk (255=bútor)
    out_path: str
) -> str:
    """Két 8-bit bináris maszk AND-je, méretet a mask_a-hoz igazítva."""
    a = cv2.imread(mask_a_path, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(mask_b_path, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        raise FileNotFoundError("Maszk olvasási hiba (A vagy B).")

    if b.shape != a.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)

    a = (a > 127).astype(np.uint8) * 255
    b = (b > 127).astype(np.uint8) * 255
    out = cv2.bitwise_and(a, b)
    cv2.imwrite(out_path, out)
    # Várunk amíg biztosan ott lesz
    for i in range(5):
        if os.path.exists(str(out_path)):
            break
        time.sleep(0.2)
    else:
        raise FileNotFoundError(f"mask nem található mentés után sem: {str(out_path)}")
    return str(Path(out_path).resolve())

def or_masks(
    mask_a_path: str,
    mask_b_path: str,
    out_path: str
) -> str:
    """Két 8-bit bináris maszk OR-ja (unió), méretet a mask_a-hoz igazítva."""
    a = cv2.imread(mask_a_path, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(mask_b_path, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        raise FileNotFoundError("Maszk olvasási hiba (A vagy B).")

    if b.shape != a.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)

    a = (a > 127).astype(np.uint8) * 255
    b = (b > 127).astype(np.uint8) * 255
    out = cv2.bitwise_or(a, b)

    # Morfológiai tisztítás (kitöltés + dilate, hogy biztos lefedjen mindent)
    kernel = np.ones((7, 7), np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    out = cv2.dilate(out, kernel, iterations=2)

    # Szélek lágyítása (feathering)
    out = cv2.GaussianBlur(out, (15, 15), 0)

    cv2.imwrite(out_path, out)
    for i in range(5):
        if os.path.exists(str(out_path)):
            break
        time.sleep(0.2)
    else:
        raise FileNotFoundError(f"mask nem található mentés után sem: {str(out_path)}")
    return str(Path(out_path).resolve())

