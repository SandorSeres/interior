# File: chainlit_app/Dockerfile
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Rendszerfüggőségek OpenCV-hez és letöltésekhez
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git wget curl ca-certificates tini \
      libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# (Opcionális) Torch index előkészítése – saját CUDA-hoz igazítható buildnél:
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 .
ARG TORCH_INDEX_URL=
ENV TORCH_INDEX_URL=${TORCH_INDEX_URL}

# Előbb csak requirements, hogy a cache működjön
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    && if [ -n "$TORCH_INDEX_URL" ]; then \
         pip install --index-url "$TORCH_INDEX_URL" torch torchvision torchaudio; \
       fi \
    && pip install -r requirements.txt

# (Opcionális) SAM súly letöltése build-kor – ha volume felülírja /app/models-t, nyugodtan töröld ezt a blokkot
ARG SAM_VARIANT=vit_h
ARG SAM_MODEL_URL=https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
ENV SAM_VARIANT=${SAM_VARIANT}
ENV SAM_CHECKPOINT=/app/models/sam/sam_${SAM_VARIANT}.pth
RUN mkdir -p /app/models/sam /app/models/dino /app/models/lama \
    && echo "Letöltés: ${SAM_MODEL_URL} → ${SAM_CHECKPOINT}" \
    && (wget -q "${SAM_MODEL_URL}" -O "${SAM_CHECKPOINT}" || echo "SAM letöltés kihagyva (URL hibás vagy offline).")

# App forrás
COPY . /app

# Futás közbeni könyvtárak (Chainlit feltöltések + session tár)
RUN mkdir -p /app/.files /app/sessions

EXPOSE 8000

# Egyszerű egészséges kilépés és PID 1 kezelés
ENTRYPOINT ["/usr/bin/tini", "--"]

# Chainlit indulás
CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000"]

