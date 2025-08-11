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

Megjegyzés:
- A .files alatti feltöltéseket NEM mozgatjuk azonnal, mert a Chainlit UI
  a feltöltés után még onnan szolgálja ki az előnézetet. Helyette másolunk,
  és egy külön .files takarító törli a régi fájlokat TTL után.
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

import chainlit as cl
from chainlit import File
from dotenv import load_dotenv
from openai import OpenAI

# ---- Projekt modulok ---------------------------------------------------------
from sd_client import generate_image, remove_furniture_with_inpainting
from sam_segment import run_sam_segmentation

# ──────────────────────────────────────────────────────────────────────────────
# Konfiguráció és OpenAI kliens
# ──────────────────────────────────────────────────────────────────────────────
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Please set the OPENAI_API_KEY environment variable in your .env!")

_oai_client = OpenAI()

# Session mappák és TTL
SESSION_TTL_SECONDS: int = 2 * 60 * 60  # 2 óra
SESSIONS_ROOT: Path = Path("sessions")

# Debug (APP_DEBUG=true)
DEBUG = os.getenv("APP_DEBUG", "false").lower() in ("1", "true", "yes", "on")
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

    if not data.get("style"):
        await cl.Message(content="⚠️ Nem választottál stílust. Kérlek jelölj ki legalább egyet!").send()
        return

    input_candidates = sorted(Path(paths["input_dir"]).glob("input.*"))
    if not input_candidates:
        await cl.Message(content="⚠️ Nem találom az input képet. Kérlek tölts fel egy szobaképet!").send()
        return
    input_path = input_candidates[0]
    mask_path = Path(paths["mask_dir"]) / "mask.png"
    clean_path = Path(paths["input_dir"]) / "input_clean.png"

    await cl.Message(content="🔄 Bútor-eltávolítás és inpainting...").send()

    try:
        await asyncio.to_thread(
            run_sam_segmentation,
            image_path=str(input_path),
            mask_output=str(mask_path),
        )
    except Exception as e:
        await cl.Message(content=f"❌ Hiba a SAM futtatásakor: {e}").send()
        return

    try:
        await cl.Message(content="🧽 Inpainting fut...").send()
        await asyncio.to_thread(
            remove_furniture_with_inpainting,
            str(input_path),
            str(mask_path),
            str(clean_path),
        )
    except Exception as e:
        await cl.Message(content=f"❌ Hiba az inpainting során: {e}").send()
        return

    data["clean_image"] = str(clean_path)
    set_state(data)

    await cl.Message(content="✅ Bútormentes szoba kész! Generálom a terveket...").send()

    results: List[cl.Image] = []
    for style in data["style"]:
        touch_ttl(paths)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        furn_names = [Path(p).name for p in data.get("furnitures", [])]
        prompt_hu = (
            f"Szoba újratervezése. Típus: {data.get('room_type','')}, "
            f"Stílus: {style}, Színek: {data.get('colors','')}, "
            f"Megtartandó: {data.get('keep_furniture','')}, Igények: {data.get('needs','')}. "
            f"Használja a feltöltött bútorokat: {', '.join(furn_names)}."
        )
        await cl.Message(content=prompt_hu).send()

        prompt_en = await translate_to_en(prompt_hu)

        # Képgenerálás stílusonként – közvetlenül a session outputs/ mappába írunk
        results: List[cl.Image] = []
        for style in data["style"]:
            touch_ttl(paths)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            furn_names = [Path(p).name for p in data.get("furnitures", [])]
            prompt_hu = (
                f"Szoba újratervezése. Típus: {data.get('room_type','')}, "
                f"Stílus: {style}, Színek: {data.get('colors','')}, "
                f"Megtartandó: {data.get('keep_furniture','')}, Igények: {data.get('needs','')}. "
                f"Használja a feltöltött bútorokat: {', '.join(furn_names)}."
            )
            await cl.Message(content=prompt_hu).send()

            prompt_en = await translate_to_en(prompt_hu)

            try:
                out_path = await asyncio.to_thread(
                    generate_image,
                    prompt_en,
                    style,
                    str(paths["out_dir"]),
                    # IMG2IMG mód bekapcsolása:
                    init_image_path=data.get("clean_image"),   # <-- EZ A LÉNYEG
                    denoising_strength=0.55,                   # finom átalakítás
                    # igény szerint:
                    sampler_name="DPM++ 2M Karras",
                    steps=28,
                    cfg_scale=6.5,
                )
            except Exception as e:
                await cl.Message(content=f"❌ Hiba a képgenerálásnál ({style}): {e}").send()
                continue

        await cl.Message(content="✅ Kész a kép").send()
        results.append(cl.Image(name=Path(out_path).name, path=str(out_path), display="inline"))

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

