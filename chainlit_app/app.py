# File: chainlit_app/app.py
"""
Interior Designer AI – Chainlit alkalmazás (TELJES, RÉSZLETES VERZIÓ)

Fő funkciók:
- Per-session fájlkezelés (sessions/<sid>/input|furnitures|mask|outputs)
- TTL takarítás: 2 óra inaktivitás után automatikus törlés
- Fájlfeltöltés kezelése (message.elements és/vagy cl.user_session.files, .files fallback)
- SAM (Segment Anything) maszkkészítés session-útvonalakkal
- Inpainting (bútor-eltávolítás) explicit input/mask/output útvonalakkal
- HU ➜ EN promptfordítás OpenAI-val (gpt-4o-mini)
- Stable Diffusion txt2img session-outputs mappába
- Stílusválasztás, szavazás, módosítási kör
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4
import traceback

import cv2 as cv
import numpy as np

# Chainlit / env / OpenAI
import chainlit as cl
from chainlit import File
from dotenv import load_dotenv
from openai import OpenAI

from inpaint_factory import run_inpaint

# ---- Projekt modulok ---------------------------------------------------------
from sd_client import (
    generate_image,
    remove_furniture_with_inpainting,
    clean_room_prompt_only,
    refine_room_surfaces,
    compose_with_furniture,
    make_rembg_foreground_mask,
    and_masks,   # <- kell az AND
    or_masks,    # marad, ha később kellene
)

from sam_segment import run_sam_segmentation, SamSegConfig

from hybrid_cleanup import (
    make_diff_mask as hc_make_diff_mask,   # (orig, sd_inpaint, maskless, params, roi_mask_u8=None)
    smart_hybrid_blend,                    # végső regionális kompozit (SD/LaMa/maskless)
    HybridParams,
    mask_iou,
)

# ──────────────────────────────────────────────────────────────────────────────
# Konfiguráció és OpenAI kliens
# ──────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# Konfiguráció és OpenAI kliens
# ──────────────────────────────────────────────────────────────────────────────
load_dotenv()
USE_MASKLESS_CLEANUP = True
# Maszk-kombináció mód: "and" (ajánlott) vagy "or"
MASK_COMBINE_MODE = os.getenv("MASK_COMBINE_MODE", "and").strip().lower()  # "and" | "or"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Please set the OPENAI_API_KEY environment variable in your .env!")

_oai_client = OpenAI()

# Session mappák és TTL
SESSION_TTL_SECONDS: int = 2 * 60 * 60  # 2 óra
SESSIONS_ROOT: Path = Path(os.getenv("OUTPUT_DIR", "sessions")).resolve()

# Debug / hibrid-kapcsolók env-ből
DEBUG = os.getenv("APP_DEBUG", "false").lower() in ("1", "true", "yes", "on")
FORCE_INPAINT_ONLY = os.getenv("FORCE_INPAINT_ONLY", "0").lower() in ("1", "true", "yes", "on")
ALLOW_MASKLESS_INSIDE = os.getenv("ALLOW_MASKLESS_INSIDE", "0").lower() in ("1", "true", "yes", "on")
DILATE_FURNITURE = int(os.getenv("DILATE_FURNITURE", "2"))

BASE_DIR = Path(__file__).parent.resolve()
DOTFILES_ROOT = BASE_DIR / ".files"  # Chainlit ide teszi a nyers feltöltéseket
DOTFILES_TTL_SECONDS: int = SESSION_TTL_SECONDS  # ugyanaz a TTL

def dprint(*args, **kwargs):
    if DEBUG:
        print("[DEBUG]", *args, **kwargs)

# ──────────────────────────────────────────────────────────────────────────────
# Stílusok betöltése (rugalmas formátum támogatása)
# ──────────────────────────────────────────────────────────────────────────────
with open(BASE_DIR / "styles.json", "r", encoding="utf-8") as f:
    _styles_raw = json.load(f)

if isinstance(_styles_raw, list):
    if _styles_raw and isinstance(_styles_raw[0], dict):
        STYLES: List[str] = [str(s.get("name", str(s))) for s in _styles_raw]
    else:
        STYLES = [str(s) for s in _styles_raw]
else:
    STYLES = [str(_styles_raw)]

# ──────────────────────────────────────────────────────────────────────────────
# Segédfüggvények
# ──────────────────────────────────────────────────────────────────────────────
def _slug(s: str) -> str:
    s = (s or "").strip()
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in s)[:64]

def _copy_preserve(src: Path, dst: Path) -> None:
    """
    Biztonságos másolás: a .files alatti fájlt átmásoljuk a session könyvtárba.
    Nem töröljük a forrást, hogy a Chainlit UI továbbra is ki tudja szolgálni
    az előnézetet. A .files takarító majd eltávolítja később.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))

def _abs_rel(*parts: str) -> Path:
    """OUTPUT_DIR/SESSIONS_ROOT alá mutató abszolút elérési út."""
    return SESSIONS_ROOT.joinpath(*parts)

def add_file_if_exists(elements: List[cl.Image], rel_path: Path | str, name: str, display: str = "inline") -> None:
    """
    rel_path: SESSIONS_ROOT-ön belüli relatív út (pl. f"{sid}/mask/diff_mask.png")
    Csak akkor adja az elemekhez, ha a fájl létezik.
    """
    rp = Path(rel_path)
    p = rp if rp.is_absolute() else _abs_rel(str(rp))
    if p.is_file():
        elements.append(cl.Image(path=str(p), name=name, display=display))

async def translate_to_en(text: str) -> str:
    """HU ➜ EN fordítás képgenerálási promptokhoz. Hiba esetén visszaadja a HU szöveget."""
    try:
        resp = await asyncio.to_thread(
            _oai_client.chat.completions.create,
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise translator. Translate from Hungarian to concise, "
                        "fluent English suitable for image generation prompts. Keep style terms; "
                        "omit preambles; return only the translation."
                    ),
                },
                {"role": "user", "content": text},
            ],
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        dprint("translate_to_en error:", e)
        return text

# ──────────────────────────────────────────────────────────────────────────────
# Session-állapot és útvonalak
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_STATE: Dict[str, Any] = {
    "sid": None,
    "image_uploaded": False,
    "furnitures": [],          # list[str] – session-abszolút fájlutak
    "room_type": None,
    "keep_furniture": None,
    "colors": None,
    "needs": None,
    "style": [],               # list[str]
    "selected_style": None,
    "mod_pending": False,
    "modification_note": None,
    "clean_image": None,       # inpaintingelt szoba (opcionális)
    "processed_uploads": [],   # már feldolgozott path-ok (duplikáció ellen)
}

def get_state() -> Dict[str, Any]:
    data = cl.user_session.get("user_data")
    if data is None:
        data = DEFAULT_STATE.copy()
        cl.user_session.set("user_data", data)
    return data

def set_state(data: Dict[str, Any]) -> None:
    cl.user_session.set("user_data", data)

def _ensure_session_dirs(sid: str) -> Dict[str, Path]:
    base = SESSIONS_ROOT / sid
    paths: Dict[str, Path] = {
        "base": base,
        "input_dir": base / "input",
        "furn_dir": base / "furnitures",
        "mask_dir": base / "mask",
        "out_dir": base / "outputs",
        "heartbeat": base / ".heartbeat",
    }
    for key, p in paths.items():
        if key != "heartbeat":
            p.mkdir(parents=True, exist_ok=True)
    paths["heartbeat"].touch(exist_ok=True)
    return paths

def get_paths() -> Dict[str, Path]:
    data = get_state()
    sid = data.get("sid")
    if not sid:
        sid = uuid4().hex
        data["sid"] = sid
        set_state(data)
    return _ensure_session_dirs(sid)

def touch_ttl(paths: Dict[str, Path]) -> None:
    hb: Path = paths["heartbeat"]
    hb.parent.mkdir(parents=True, exist_ok=True)
    hb.touch(exist_ok=True)

async def _cleanup_when_expired(base_dir: Path) -> None:
    """Session TTL takarító."""
    hb = base_dir / ".heartbeat"
    while True:
        await asyncio.sleep(60)
        try:
            if not hb.exists():
                shutil.rmtree(base_dir, ignore_errors=True)
                return
            age = time.time() - hb.stat().st_mtime
            if age > SESSION_TTL_SECONDS:
                shutil.rmtree(base_dir, ignore_errors=True)
                return
        except Exception as e:
            dprint("session cleanup error:", e)
            continue

async def _cleanup_dotfiles() -> None:
    """
    .files takarító (külön a Chainlit nyers feltöltéseihez).
    Időnként végigmegy a .files-on és törli a régi fájlokat, valamint üres könyvtárakat.
    """
    while True:
        await asyncio.sleep(300)  # 5 percenként
        try:
            if not DOTFILES_ROOT.exists():
                continue
            now = time.time()
            # Fájlok törlése TTL alapján
            for p in DOTFILES_ROOT.rglob("*"):
                try:
                    if p.is_file():
                        if now - p.stat().st_mtime > DOTFILES_TTL_SECONDS:
                            p.unlink(missing_ok=True)
                except FileNotFoundError:
                    continue
                except Exception as e:
                    dprint("dotfiles file cleanup error:", e)
                    continue
            # Üres dir-ek törlése (mélyről indulva)
            dirs = sorted([d for d in DOTFILES_ROOT.rglob("*") if d.is_dir()], key=lambda d: len(d.parts), reverse=True)
            for d in dirs:
                try:
                    d.rmdir()
                except OSError:
                    pass
        except Exception as e:
            dprint("dotfiles cleanup loop error:", e)
            continue

def _extract_new_uploads_from_session_files() -> List[Path]:
    """
    Robusztus feltöltés-olvasás:
    1) próbáljuk a cl.user_session.files listát
    2) ha nincs ott semmi, fallback: beolvassuk a BASE_DIR/.files alatti friss képeket
    Csak azokat adjuk vissza, amelyeket még nem dolgoztunk fel.
    """
    data = get_state()
    already = set(data.get("processed_uploads", []))
    new_paths: List[Path] = []

    # 1) Elsődleges: cl.user_session.files
    session_files = getattr(cl.user_session, "files", None)
    if session_files:
        for sf in session_files:
            path = getattr(sf, "path", None)
            if not path and isinstance(sf, dict):
                path = sf.get("path")
            if not path and isinstance(sf, str):
                path = sf
            if not path:
                continue
            if path in already:
                continue
            if os.path.exists(path):
                new_paths.append(Path(path))
                already.add(path)

    # 2) Fallback: .files/ alól friss képek (csak ha eddig nem találtunk semmit)
    if not new_paths and DOTFILES_ROOT.exists():
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        for p in DOTFILES_ROOT.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in exts:
                continue
            spath = str(p)
            if spath in already:
                continue
            try:
                mtime_age = time.time() - p.stat().st_mtime
            except FileNotFoundError:
                continue
            if mtime_age > 10 * 60:
                # csak friss feltöltéseket engedünk (10 percen belül)
                continue
            new_paths.append(p)
            already.add(spath)

    if new_paths:
        dprint("New uploads:", [str(p) for p in new_paths])

    data["processed_uploads"] = list(already)
    set_state(data)
    return new_paths

# ──────────────────────────────────────────────────────────────────────────────
# Chat lifecycle
# ──────────────────────────────────────────────────────────────────────────────
@cl.on_chat_start
async def on_start() -> None:
    data = DEFAULT_STATE.copy()
    data["sid"] = uuid4().hex
    set_state(data)

    paths = get_paths()
    touch_ttl(paths)

    # Indítjuk a session- és .files-takarítót
    asyncio.create_task(_cleanup_when_expired(paths["base"]))
    asyncio.create_task(_cleanup_dotfiles())

    await cl.Message(
        content="👋 Üdv! Tölts fel egy szobaképet (jpg/png), vagy írd le, miben segíthetek."
    ).send()

# ──────────────────────────────────────────────────────────────────────────────
# Üzenetkezelő
# ──────────────────────────────────────────────────────────────────────────────
@cl.on_message
async def main(message: cl.Message) -> None:
    data = get_state()
    paths = get_paths()
    touch_ttl(paths)

    text = (message.content or "").strip()

    # ---- Fájlfeltöltések kezelése -------------------------------------------
    new_paths = _extract_new_uploads_from_session_files()

    # Fallback: ha a te Chainlit-ed mégis message.elements-ben adná
    elements = getattr(message, "elements", []) or []
    file_elements: List[File] = [el for el in elements if isinstance(el, File)]
    for el in file_elements:
        if el and getattr(el, "path", None) and os.path.exists(el.path):
            new_paths.append(Path(el.path))

    # Ha érkeztek új fájlok, MÁSOLJUK a session könyvtárba
    if new_paths:
        for src in new_paths:
            if not data.get("image_uploaded"):
                ext = (src.suffix.lower() or ".jpg")
                dest = paths["input_dir"] / f"input{ext}"
                _copy_preserve(src, dest)
                data["image_uploaded"] = True
                data["furnitures"] = []
                set_state(data)
                await cl.Message(content="✅ Szobakép feltöltve. Mi a szoba funkciója?").send()
                return
            else:
                idx = len(data["furnitures"]) + 1
                ext = (src.suffix.lower() or ".png")
                dest = paths["furn_dir"] / f"furniture_{idx}{ext}"
                _copy_preserve(src, dest)
                data["furnitures"].append(str(dest))
                set_state(data)
                await cl.Message(
                    content=(
                        f"🪑 Bútordarab feltöltve: {dest.name}. "
                        "Tölts fel még bútorokat, vagy írd be 'kész' a folytatáshoz."
                    )
                ).send()
                return

    # ---- „kész” kulcsszó a bútortöltés lezárására ---------------------------
    if data.get("image_uploaded") and text.lower() == "kész":
        await cl.Message(content="🔄 Folytassuk a tervezést! Mi a szoba funkciója?").send()
        return

    # ---- Szoba funkciója -----------------------------------------------------
    if not data.get("room_type"):
        if not text:
            await cl.Message(content="ℹ️ Kérlek, írd le a szoba funkcióját (pl. nappali, háló).").send()
            return
        data["room_type"] = text
        set_state(data)
        await cl.Message(
            content="🪑 Van olyan bútor, amit meg kell tartani? (vagy folytasd a bútorfeltöltéssel)"
        ).send()
        return

    # ---- Megtartandó bútorok -------------------------------------------------
    if not data.get("keep_furniture"):
        data["keep_furniture"] = text
        set_state(data)
        await cl.Message(content="🎨 Milyen színeket kedvelsz vagy kerülnél?").send()
        return

    # ---- Színpreferenciák ----------------------------------------------------
    if not data.get("colors"):
        data["colors"] = text
        set_state(data)
        await cl.Message(content="💡 Szükséged van extra tárolóra, ülőhelyre vagy világításra?").send()
        return

    # ---- Egyéb igények -------------------------------------------------------
    if not data.get("needs"):
        data["needs"] = text
        set_state(data)
        style_actions = [
            cl.Action(name="style_add", label=s, payload={"style": s}) for s in STYLES
        ] + [cl.Action(name="style_done", label="Kész", payload={})]
        await cl.Message(
            content=(
                "🎭 Milyen stílus(oka)t szeretnél kipróbálni? "
                "Kattints a stílusokra, majd a 'Kész'-re."
            ),
            actions=style_actions,
        ).send()
        return

    # ---- Módosítási jegyzet --------------------------------------------------
    if data.get("mod_pending"):
        note = text
        data["modification_note"] = note
        data["mod_pending"] = False
        set_state(data)
        await cl.Message(content=f"📌 Jegyeztem a módosítást: '{note}'").send()
        return

    await cl.Message(content="ℹ️ Tölts fel képet vagy válassz stílust a továbblépéshez.").send()

# ──────────────────────────────────────────────────────────────────────────────
# Action callback-ek
# ──────────────────────────────────────────────────────────────────────────────
@cl.action_callback("style_add")
async def style_add(action: cl.Action) -> None:
    data = get_state()
    paths = get_paths()
    touch_ttl(paths)

    sel = action.payload.get("style")
    if sel and sel not in data["style"]:
        data["style"].append(sel)
        set_state(data)

    remaining = [s for s in STYLES if s not in data["style"]]
    style_actions = [
        cl.Action(name="style_add", label=s, payload={"style": s}) for s in remaining
    ] + [cl.Action(name="style_done", label="Kész", payload={})]

    await cl.Message(
        content=f"✅ Hozzáadva: {sel}. Válassz tovább, vagy kattints a 'Kész'-re.",
        actions=style_actions,
    ).send()

@cl.action_callback("style_done")
async def style_done(action: cl.Action) -> None:
    data = get_state()
    paths = get_paths()
    touch_ttl(paths)

    USE_HYBRID_CLEANUP = os.getenv("ROOM_CLEAN_HYBRID", "1").lower() in ("1", "true", "yes", "on")

    if not data.get("style"):
        await cl.Message(content="⚠️ Nem választottál stílust. Kérlek jelölj ki legalább egyet!").send()
        return

    # 1) Input ellenőrzés
    input_candidates = sorted(Path(paths["input_dir"]).glob("input.*"))
    if not input_candidates:
        await cl.Message(content="⚠️ Nem találom az input képet. Kérlek tölts fel egy szobaképet!").send()
        return
    input_path = input_candidates[0]

    # Session-útvonalak
    mask_path            = Path(paths["mask_dir"])  / "mask_sam.png"
    rembg_mask_path      = Path(paths["mask_dir"])  / "mask_rembg.png"
    final_mask_path      = Path(paths["mask_dir"])  / "mask_final.png"          # SAM ∩ REMBG
    hybrid_mask_path     = Path(paths["mask_dir"])  / "mask_hybrid.png"         # (SAM∩REMBG) ∩ DIFF
    diff_mask_path       = Path(paths["mask_dir"])  / "diff_mask.png"
    clean_sam_path       = Path(paths["input_dir"]) / "clean_sam.png"
    clean_maskless_path  = Path(paths["input_dir"]) / "clean_maskless.png"
    clean_hybrid_path    = Path(paths["input_dir"]) / "clean_hybrid.png"
    refined_path         = Path(paths["input_dir"]) / "clean_refined.png"

    # 2) SAM + REMBG + inpainting
    sam_ok = False
    try:
        await cl.Message(content="🧩 SAM maszk készítése...").send()
        # Kép → maszk (np.uint8). Beolvassuk a képet és mentjük a maszkot.
        def _run_sam_and_save(img_path: str, out_path: str) -> None:
            img_bgr = cv.imread(img_path, cv.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(f"Nem sikerült beolvasni: {img_path}")
            cfg = SamSegConfig()
            mask_u8 = run_sam_segmentation(img_bgr, cfg)  # 0/255
            out_p = Path(out_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv.imwrite(str(out_p), mask_u8)

        await asyncio.to_thread(_run_sam_and_save, str(input_path), str(mask_path))

        await cl.Message(content="🧠 REMBG bútor-maszk készítése...").send()
        await asyncio.to_thread(
            make_rembg_foreground_mask,
            str(input_path),
            str(rembg_mask_path),
            0.6,     # threshold – ha kevés bútor kerül bele, vidd le 0.5-re
            8,       # dilate_px
            3,       # blur_px
        )



        # SAM ∩/∪ REMBG → végső maszk (fehér = amit cserélünk)
        if MASK_COMBINE_MODE == "or":
            await asyncio.to_thread(or_masks, str(mask_path), str(rembg_mask_path), str(final_mask_path))
            await cl.Message(content="🔗 SAM ∪ REMBG maszk kész. Inpainting indul...").send()
        else:
            # Alap: metszet – általában megbízhatóbb az eltávolítandó bútorokra
            await asyncio.to_thread(and_masks, str(mask_path), str(rembg_mask_path), str(final_mask_path))
            await cl.Message(content="🔗 SAM ∩ REMBG maszk kész. Inpainting indul...").send()


        await asyncio.to_thread(
            run_inpaint,
            str(input_path),
            str(final_mask_path),
            # prompt, negative, out_path (az interface egységes)
            "empty room, clean walls and floor, windows and doors intact, straight lines, realistic lighting",
            "furniture, clutter, people, text, watermark, artifacts, multiple sofas, duplicate furniture",
            str(clean_sam_path),
        )

        sam_ok = True
    except Exception as e:
        await cl.Message(content=f"⚠️ SAM+inpainting kihagyva: {e}").send()

    # 3) Maszk nélküli tisztítás (img2img, ControlNet opcióval)
    maskless_ok = False
    try:
        await cl.Message(content="🧹 Maszk nélküli tisztítás (img2img)...").send()
        await asyncio.to_thread(
            clean_room_prompt_only,
            str(input_path),
            str(clean_maskless_path),
            steps=30,
            cfg_scale=6.0,
            denoising_strength=0.78,   # ha marad bútor: 0.80–0.85
            sampler_name="DPM++ 2M Karras",
            keep_windows=True,
            keep_doors=True,
            use_controlnet=True,
            use_canny=True,
            use_depth=False,
        )
        maskless_ok = True
    except Exception as e:
        await cl.Message(content=f"⚠️ Maskless clean kihagyva: {e}").send()

    # 4) Hibrid tisztítás (ha mindkettő sikerült)
    final_clean_path: str | None = None
    if USE_HYBRID_CLEANUP and sam_ok and maskless_ok:
        try:
            await cl.Message(content="🧬 Hibrid maszk és összefésülés...").send()

            # Diff-maszk: CSAK a bútor-maszkon belül (stabilabb)
            def _make_and_save_diff(orig_p: str, sd_p: str, maskless_p: str, roi_p: str, out_p: str) -> None:
                ob = cv.imread(orig_p, cv.IMREAD_COLOR)
                sb = cv.imread(sd_p, cv.IMREAD_COLOR)
                mb = cv.imread(maskless_p, cv.IMREAD_COLOR)
                roi = cv.imread(roi_p, cv.IMREAD_GRAYSCALE)
                hp = HybridParams()  # csak defaultok a diffhez
                diff = hc_make_diff_mask(ob, sb, mb, hp, roi_mask_u8=roi)  # {0,255}
                Path(out_p).parent.mkdir(parents=True, exist_ok=True
                                         )
                cv.imwrite(out_p, diff)

            await asyncio.to_thread(
                _make_and_save_diff,
                str(input_path),
                str(clean_sam_path),
                str(clean_maskless_path),
                str(final_mask_path),
                str(diff_mask_path),
            )

            # (SAM ∩ REMBG) ∩ DIFF → hibrid maszk
            def _and_masks(a_path: str, b_path: str, out_path: str) -> None:
                a = cv.imread(a_path, cv.IMREAD_GRAYSCALE)
                b = cv.imread(b_path, cv.IMREAD_GRAYSCALE)
                if a is None or b is None:
                    raise FileNotFoundError("Maszk olvasási hiba (hibrid AND).")
                if b.shape != a.shape:
                    b = cv.resize(b, (a.shape[1], a.shape[0]), interpolation=cv.INTER_NEAREST)
                out = cv.bitwise_and((a > 127).astype(np.uint8) * 255, (b > 127).astype(np.uint8) * 255)
                cv.imwrite(out_path, out)

            await asyncio.to_thread(_and_masks, str(final_mask_path), str(diff_mask_path), str(hybrid_mask_path))

            # Végső kompozit: smart_hybrid_blend
            def _blend_and_save(orig_p: str, sd_p: str, maskless_p: str, fmask_p: str, out_p: str, debug: bool) -> None:
                ob = cv.imread(orig_p, cv.IMREAD_COLOR)
                sb = cv.imread(sd_p, cv.IMREAD_COLOR)
                mb = cv.imread(maskless_p, cv.IMREAD_COLOR)
                fm = cv.imread(fmask_p, cv.IMREAD_GRAYSCALE)
                hp = HybridParams(
                    debug_dir=str(Path(paths["base"]) / "outputs" / "debug" / "hybrid") if debug else None,
                    force_inpaint_only=FORCE_INPAINT_ONLY,
                    allow_maskless_inside=ALLOW_MASKLESS_INSIDE,
                    dilate_furniture=DILATE_FURNITURE,
                )
                out = smart_hybrid_blend(ob, sb, mb, fm, params=hp.__dict__)
                cv.imwrite(out_p, out)

            await asyncio.to_thread(
                _blend_and_save,
                str(input_path),
                str(clean_sam_path),
                str(clean_maskless_path),
                str(hybrid_mask_path),
                str(clean_hybrid_path),
                DEBUG,
            )
            final_clean_path = str(clean_hybrid_path)
        except Exception as e:
            tb = traceback.format_exc()
            await cl.Message(content=f"⚠️ Hibrid összefésülés nem sikerült:\n{e}\n\nRészletek:\n{tb}").send()
            print("⚠️ Hibrid összefésülés traceback:\n", tb)

    # 5) Fallback: ami sikerült, azt használjuk alapnak
    if final_clean_path is None:
        if maskless_ok:
            final_clean_path = str(clean_maskless_path)
        elif sam_ok:
            final_clean_path = str(clean_sam_path)
        else:
            await cl.Message(content="❌ Nem sikerült szobatisztítást készíteni.").send()
            return

    # 6) Felületfinomítás (opcionális, kis denoise)
    staged_base = Path(final_clean_path)
    try:
        await cl.Message(content="🪄 Felületfinomítás...").send()
        await asyncio.to_thread(refine_room_surfaces, str(staged_base), str(refined_path))
        staged_base = refined_path
    except Exception as e:
        await cl.Message(content=f"⚠️ Finomítás kihagyva: {e}").send()

    # 7) Bútorok rákomponálása (ha adott a user)
    staged_path = Path(staged_base)
    try:
        if data.get("furnitures"):
            staged_path = Path(
                compose_with_furniture(
                    base_image_path=str(staged_base),
                    furniture_paths=data["furnitures"],
                    placements=None,      # [(x,y,w,h), ...] ha később pozícionálsz
                    remove_bg=True,       # rembg-vel vág
                    out_path=str(Path(paths["input_dir"]) / "staged.png"),
                )
            )
            await cl.Message(content="🧩 A feltöltött bútorokat ráhelyeztem a szobára.").send()
    except Exception as e:
        await cl.Message(content=f"⚠️ Bútor-kompozit kihagyva: {e}").send()
        staged_path = Path(staged_base)  # fallback

    # 8) Köztes állapotok a chaten (diagnosztika) – csak létező fájlokat küldünk
    elements: List[cl.Image] = []
    add_file_if_exists(elements, f"{data['sid']}/input/{Path(input_path).name}", "input")

    if sam_ok:
        add_file_if_exists(elements, f"{data['sid']}/mask/{mask_path.name}", "mask_sam")
        add_file_if_exists(elements, f"{data['sid']}/mask/{rembg_mask_path.name}", "mask_rembg")
        add_file_if_exists(elements, f"{data['sid']}/mask/{final_mask_path.name}", "mask_final")
        add_file_if_exists(elements, f"{data['sid']}/input/{clean_sam_path.name}", "clean_sam")

    if maskless_ok:
        add_file_if_exists(elements, f"{data['sid']}/input/{clean_maskless_path.name}", "clean_maskless")

    if USE_HYBRID_CLEANUP and sam_ok and maskless_ok:
        add_file_if_exists(elements, f"{data['sid']}/mask/{diff_mask_path.name}", "diff_mask")
        add_file_if_exists(elements, f"{data['sid']}/mask/{hybrid_mask_path.name}", "mask_hybrid")
        add_file_if_exists(elements, f"{data['sid']}/input/{clean_hybrid_path.name}", "clean_hybrid")

    add_file_if_exists(elements, f"{data['sid']}/input/{Path(staged_path).name}", "staged_base")

    if elements:
        await cl.Message(content="🔍 Köztes képek:", elements=elements).send()

    await cl.Message(content="✅ Alapkép kész! Generálom a stílusvariációkat...").send()

    # 9) Stílusonkénti generálás – IMG2IMG a staged képpel
    results: List[cl.Image] = []
    have_furn_imgs = bool(data.get("furnitures"))
    base_for_gen = str(staged_path if have_furn_imgs else staged_base)

    for st in list(data["style"]):
        touch_ttl(paths)

        furn_names = [Path(p).name for p in data.get("furnitures", [])]

        if have_furn_imgs:
            # Van rákomponált bútor → harmonizálás
            denoise = 0.38
            prompt_hu = (
                f"{(data.get('room_type','szoba') or 'szoba').capitalize()} finom harmonizálása "
                f"{st} stílusban. "
                f"Tartsd meg a már ráhelyezett bútorokat "
                f"({', '.join(furn_names) or 'feltöltött bútorok'}). "
                f"Harmonizáld a színeket és anyagokat: {data.get('colors','')}. "
                f"Legyen letisztult, rendezett, minimalista összhatás, "
                f"kiegyensúlyozott természetes és kiegészítő fényekkel. "
                f"Minden bútordarabból csak egy szerepeljen, ne legyenek duplikációk."
            )
            # Pozitív prompt bővítve (másik repo alapján)
            prompt_base = (
                "Raw photo, interior design, studio quality, ambient lighting, "
                "perfect window, volumetric lighting, textiles pillows, "
                f"{st} style"
            )
        else:
            # Nincs feltöltött bútor → teljes berendezés kérése
            denoise = 0.68  # ha üres marad: 0.72–0.75
            prompt_hu = (
                f"Minimalista és letisztult szoba újratervezése. "
                f"Típus: {data.get('room_type','')}, "
                f"Stílus: {st}, "
                f"Színek: {data.get('colors','')}. "
                f"Nyitott tér, kevés dekoráció, elegáns és rendezett elrendezés, "
                f"lágy természetes fény. "
                f"Minden bútordarabból csak egy szerepeljen, ne legyenek ismétlődések."
            )
            prompt_base = (
                "Raw photo, minimalistic interior design, studio quality, "
                "ambient natural light, elegant clean composition, "
                "volumetric lighting, single sofa, single table, "
                f"{st} style"
            )

        # Negatív prompt összevont (mi + másik repo)
        negative_en = """
        clutter, crowded, messy, too many pillows, excessive decorations, ornate, baroque,
        overdetailed, busy, unrealistic furniture, tacky, kitsch, chaotic,
        low quality, distorted walls, warped geometry, extra windows, extra doors,
        duplicate furniture, repeated chairs, multiple sofas, extra tables, cloned objects,
        ghost furniture, overlapping furniture, text, watermark, artifacts,
        (multiple outlets:1.9), (multiple tv screens:1.9), 2 tables, lamps, lightbulb,
        (plants:1.6), bad-hands-5, ng_deepnegative_v1_75t, EasyNegative,
        bad_prompt_version2, bad-artist-anime, bad-artist,
        bad-image-v2-39000, verybadimagenegative_v1.3,
        worst quality, jpeg artifacts, ugly, duplicate, morbid, mutilated,
        extra fingers, mutated hands, poorly drawn hands, poorly drawn face,
        mutation, deformed, blurry, dehydrated, bad anatomy,
        bad proportions, extra limbs, fused fingers, too many fingers, long neck
        """

        # Üzenetek a frontend felé
        await cl.Message(content=prompt_hu).send()
        prompt_en = await translate_to_en(prompt_hu)
        final_prompt = f"{prompt_base}. {prompt_en}"

        await cl.Message(content=f"👉 {final_prompt}").send()
        await cl.Message(content=f"🚫 {negative_en}").send()

        try:
            out_path = await asyncio.to_thread(
                run_inpaint,
                base_for_gen,       # init_image
                mask_path,          # mask_image
                final_prompt,
                negative_en,
                str(paths["out_dir"] / f"{st}.png")
            )
            await cl.Message(content=f"✅ Kész: {st}").send()
            results.append(cl.Image(name=Path(out_path).name, path=str(out_path), display="inline"))
        except Exception as e:
            await cl.Message(content=f"❌ Hiba a képgenerálásnál ({st}): {e}").send()
            continue

    # 10) Eredmények és szavazás
    if results:
        await cl.Message(content="🎨 Elkészültek a látványtervek!", elements=results).send()
        vote_actions = [cl.Action(name="style_vote", label=s, payload={"style": s}) for s in data["style"]]
        await cl.Message(content="🖼️ Melyik tetszik a legjobban?", actions=vote_actions).send()
    else:
        await cl.Message(content="⚠️ Nem sikerült képeket generálni. Próbáld meg újra kicsit később!").send()

@cl.action_callback("style_vote")
async def style_vote(action: cl.Action) -> None:
    data = get_state()
    paths = get_paths()
    touch_ttl(paths)

    sel = action.payload.get("style")
    data["selected_style"] = sel
    set_state(data)
    await cl.Message(content=f"👍 A '{sel}' stílust választottad!").send()

    await cl.Message(
        content="Szeretnél módosítást ezen a terven?",
        actions=[
            cl.Action(name="mod_request", label="Nem, így jó", payload={"mod": "no"}),
            cl.Action(name="mod_request", label="Igen, módosítást kérek", payload={"mod": "yes"}),
        ],
    ).send()

@cl.action_callback("mod_request")
async def mod_request(action: cl.Action) -> None:
    data = get_state()
    paths = get_paths()
    touch_ttl(paths)

    if action.payload.get("mod") == "no":
        await cl.Message(content="🎉 Rendben! A képek a session 'outputs/' mappájában vannak.").send()
    else:
        data["mod_pending"] = True
        set_state(data)
        await cl.Message(content="✏️ Írd le, mit szeretnél módosítani!").send()

