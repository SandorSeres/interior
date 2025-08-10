# File: automatic1111/Dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
# Turing (RTX 2070) arch
ENV TORCH_CUDA_ARCH_LIST="7.5"
# model cache bind-mounthoz (docker-compose-ban: ./models:/models)
ENV TRANSFORMERS_CACHE=/models
# xFormers: tiltsuk a Tritont/FlashAttention-t (sm80+), hagyjuk a CUTLASS-os utat
ENV XFORMERS_FORCE_DISABLE_TRITON=1

# Alap csomagok
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl zip unzip ffmpeg libgl1 python3 python3-pip ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/stable-diffusion-webui

# Repo klónozás
RUN git clone https://github.com/AUTOMATIC1111/stable-diffusion-webui .

# Pip frissítés és PyTorch CU118 telepítés
RUN pip3 install --upgrade pip setuptools wheel \
 && pip3 install --extra-index-url https://download.pytorch.org/whl/cu118 \
      torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2

# xFormers CUDA-s kerék (cu118) — NEM forrásból, NEM CPU-only!
RUN pip3 install --extra-index-url https://download.pytorch.org/whl/cu118 \
      xformers==0.0.23.post1

# A1111 függőségek
RUN pip3 install -r requirements_versions.txt

# Gyors ellenőrzés (nem bukik, csak kiír)
RUN python3 - <<EOF
import torch, xformers, importlib
print("[check] torch:", torch.__version__, "cuda:", torch.version.cuda, "is_cuda_available:", torch.cuda.is_available())
print("[check] xformers:", xformers.__version__)
try:
    import xformers.ops as xo
    print("[check] xformers.ops available:", hasattr(xo, "memory_efficient_attention"))
except Exception as e:
    print("[warn] xformers.ops import issue:", e)
EOF

# Inpainting checkpoint (SD 1.5 inpainting)
RUN mkdir -p /opt/stable-diffusion-webui/models/Stable-diffusion/ \
 && wget -q https://huggingface.co/runwayml/stable-diffusion-inpainting/resolve/main/sd-v1-5-inpainting.ckpt \
      -O /opt/stable-diffusion-webui/models/Stable-diffusion/sd-v1-5-inpainting.ckpt

# Port
EXPOSE 7860

# Indítás
CMD ["python3", "launch.py"]

