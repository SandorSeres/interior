#!/bin/bash

echo "📦 Modellek betöltése..."
mkdir -p /models/Stable-diffusion

# Példa: SD1.5 modell letöltése (választhatóan cserélhető)
cd /models/Stable-diffusion

if [ ! -f "v1-5-pruned-emaonly.safetensors" ]; then
  wget https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors
fi

echo "🚀 Indítás: AUTOMATIC1111 WebUI"
cd /opt/stable-diffusion-webui
python3 launch.py --xformers --api --listen

