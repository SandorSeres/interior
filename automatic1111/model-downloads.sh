#!/bin/bash

echo "⬇️ ControlNet modellek letöltése..."

mkdir -p /models/ControlNet

cd /models/ControlNet

# Példa: Canny alapú ControlNet modell (1.5 kompatibilis)
if [ ! -f "control_sd15_canny.pth" ]; then
  wget https://huggingface.co/lllyasviel/ControlNet/resolve/main/models/control_sd15_canny.pth
fi

# Ezt bővítheted további modellekkel is:
# - control_sd15_depth
# - control_sd15_openpose
# - stb.

echo "✅ ControlNet modellek letöltve!"

