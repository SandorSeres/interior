#!/usr/bin/env python3
import os, sys, shutil
from pathlib import Path

def log(*a): print("[bootstrap]", *a, flush=True)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def need(path: Path) -> bool:
    return not path.exists() or path.stat().st_size < 1024*1024  # <1MB -> hibás/hiányos

def dl_from_hf(repo_id: str, filename: str, dst: Path, token: str|None):
    from huggingface_hub import hf_hub_download, HfFolder
    if token:
        HfFolder.save_token(token)
    ensure_dir(dst.parent)
    log(f"Downloading {repo_id}/{filename} → {dst}")
    tmp = hf_hub_download(repo_id=repo_id, filename=filename, token=token, local_dir=dst.parent, local_dir_use_symlinks=False)
    src = Path(tmp)
    if src.resolve() != dst.resolve():
        shutil.move(str(src), str(dst))

def main():
    # Környezeti változók (compose-ból jönnek)
    token     = os.getenv("HF_TOKEN") or None
    auto_dl   = os.getenv("AUTO_DOWNLOAD", "1").lower() in ("1","true","yes","on")

    # A1111 könyvtárak
    ROOT = Path("/stable-diffusion-webui")
    SD_DIR   = ROOT / "models" / "Stable-diffusion"
    VAE_DIR  = ROOT / "models" / "VAE"
    CN_DIR   = ROOT / "extensions" / "sd-webui-controlnet" / "models"

    ensure_dir(SD_DIR); ensure_dir(VAE_DIR); ensure_dir(CN_DIR)

    if not auto_dl:
        log("AUTO_DOWNLOAD disabled — skipping.")
        return

    # SD (alapértelmezés: SDXL base)
    sd_repo = os.getenv("SD_REPO", "stabilityai/stable-diffusion-xl-base-1.0")
    sd_file = os.getenv("SD_FILE", "sd_xl_base_1.0.safetensors")
    sd_dst  = SD_DIR / sd_file

    # VAE (SDXL-hez ajánlott)
    vae_repo = os.getenv("VAE_REPO", "madebyollin/sdxl-vae-fp16-fix")
    vae_file = os.getenv("VAE_FILE", "sdxl_vae.safetensors")
    vae_dst  = VAE_DIR / vae_file

    # ControlNet (Canny példaként)
    cn_repo = os.getenv("CN_CANNY_REPO", "lllyasviel/ControlNet-v1-1")
    cn_file = os.getenv("CN_CANNY_FILE", "control_v11p_sd15_canny.pth")
    cn_dst  = CN_DIR / cn_file

    # Letöltések
    try:
        from huggingface_hub import HfApi  # gyors ellenőrzés: telepítve van-e
    except Exception as e:
        log("huggingface_hub nincs telepítve? pip install huggingface_hub", e)
        return

    # SDXL base
    if need(sd_dst):
        try:
            dl_from_hf(sd_repo, sd_file, sd_dst, token)
        except Exception as e:
            log(f"SD checkpoint letöltés sikertelen ({sd_repo}/{sd_file}):", e)

    # VAE
    if need(vae_dst):
        try:
            dl_from_hf(vae_repo, vae_file, vae_dst, token)
        except Exception as e:
            log(f"VAE letöltés sikertelen ({vae_repo}/{vae_file}):", e)

    # ControlNet Canny
    if need(cn_dst):
        try:
            dl_from_hf(cn_repo, cn_file, cn_dst, token)
        except Exception as e:
            log(f"ControlNet Canny letöltés sikertelen ({cn_repo}/{cn_file}):", e)

    # Jelentés
    for p in [sd_dst, vae_dst, cn_dst]:
        log("OK" if p.exists() else "MISSING", p)

if __name__ == "__main__":
    main()

