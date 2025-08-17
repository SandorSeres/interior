# File: automatic1111/Dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Turing (RTX 20xx) arch példaként – testre szabható
    TORCH_CUDA_ARCH_LIST="7.5" \
    # HF cache a host volume-ra
    TRANSFORMERS_CACHE=/models/hf \
    HF_HOME=/models/hf \
    HUGGINGFACE_HUB_CACHE=/models/hf \
    # xFormers: tiltsuk a Tritont/FlashAttention-t, maradjon CUTLASS út
    XFORMERS_FORCE_DISABLE_TRITON=1

# ---- Alap csomagok ----
RUN apt-get update && apt-get install -y --no-install-recommends \
      git wget curl zip unzip ffmpeg ca-certificates \
      python3 python3-pip python3-venv \
      libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ---- Munka könyvtár ----
WORKDIR /stable-diffusion-webui

# ---- Repo klónozás (sekély clone a gyorsabb buildhez) ----
ARG A1111_REPO=https://github.com/AUTOMATIC1111/stable-diffusion-webui.git
ARG A1111_REF=master
RUN git clone --depth=1 --branch "${A1111_REF}" "${A1111_REPO}" .

# ---- PyTorch + xFormers (CUDA 11.8 wheel-ek) ----
RUN python3 -m pip install --upgrade pip setuptools wheel && \
    python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
        torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 && \
    python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
        xformers==0.0.23.post1

# ---- A1111 függőségek ----
RUN python3 -m pip install -r requirements_versions.txt

# ---- (Opcionális) ControlNet extension ----
ARG INSTALL_CONTROLNET=1
ARG CONTROLNET_REPO=https://github.com/Mikubill/sd-webui-controlnet.git
RUN if [ "$INSTALL_CONTROLNET" = "1" ]; then \
      mkdir -p extensions && \
      git clone --depth=1 "$CONTROLNET_REPO" extensions/sd-webui-controlnet || true; \
    fi

# ---- Modellekhez és cache-hez mappák (compose volume-okhoz illesztve) ----
# /models → host volume (compose alatt mountoljuk)
# ControlNet modellek: /stable-diffusion-webui/extensions/sd-webui-controlnet/models
RUN mkdir -p /models \
    && mkdir -p /stable-diffusion-webui/models/Stable-diffusion \
    && mkdir -p /stable-diffusion-webui/models/VAE \
    && mkdir -p /stable-diffusion-webui/outputs \
    && mkdir -p /stable-diffusion-webui/extensions/sd-webui-controlnet/models

# ---- (Opcionális) SD1.5 inpainting checkpoint letöltése flag-gel ----
ARG DOWNLOAD_SD15_INPAINT=0
RUN if [ "$DOWNLOAD_SD15_INPAINT" = "1" ]; then \
      wget -q https://huggingface.co/runwayml/stable-diffusion-inpainting/resolve/main/sd-v1-5-inpainting.ckpt \
        -O /stable-diffusion-webui/models/Stable-diffusion/sd-v1-5-inpainting.ckpt || true; \
    fi

# Gyors környezeti ellenőrzés (nem bukik meg, csak logol)
RUN python3 - <<'EOF' || true
import torch
print("[check] torch:", torch.__version__, "cuda:", torch.version.cuda, "cuda_available:", torch.cuda.is_available())
try:
    import xformers, xformers.ops as xo
    print("[check] xformers:", xformers.__version__, "ops:", hasattr(xo, "memory_efficient_attention"))
except Exception as e:
    print("[warn] xformers import issue:", e)
EOF

# Port nyitás
EXPOSE 7860

# Indítási paraméterek kívülről állíthatók (compose ENV)
# Példa: --xformers --api --listen --enable-insecure-extension-access --cors-allow-origins=* --medvram --opt-sdp-no-mem-attention --opt-sub-quad-attention --opt-channelslast --skip-torch-cuda-test
ENV COMMANDLINE_ARGS="--api --listen"
# A1111 az ENTRYPOINT/ CMD kombinációval indul; a COMMANDLINE_ARGS kerül a végére
CMD ["bash", "-lc", "python3 launch.py $COMMANDLINE_ARGS"]

