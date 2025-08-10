FROM python:3.10-slim

WORKDIR /app
RUN apt update && apt install -y git wget && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# SAM ViT-L súly letöltése buildkor (ide kerül: /app/models/sam/sam_vit_l_0b3195.pth)
RUN mkdir -p /app/models/sam && \
    wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth \
         -O /app/models/sam/sam_vit_l_0b3195.pth

COPY . .

CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000"]

