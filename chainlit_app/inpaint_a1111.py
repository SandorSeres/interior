import base64
import os
import requests
from PIL import Image

SD_API_URL = os.getenv("SD_API_URL", "http://127.0.0.1:7860")
from huggingface_hub import login
import os

def _encode_file_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def run_a1111_inpaint(init_image: str, mask_image: str, prompt: str, negative_prompt: str, out_path: str):
    """
    Inpainting AUTOMATIC1111 API-val.
    """
    init_b64 = _encode_file_to_b64(init_image)
    mask_b64 = _encode_file_to_b64(mask_image)

    payload = {
        "init_images": [init_b64],
        "mask": mask_b64,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "denoising_strength": 0.65,
        "sampler_name": "DPM++ 2M Karras",
        "steps": 30,
        "cfg_scale": 7.0,
        "width": 768,
        "height": 768,
    }

    r = requests.post(f"{SD_API_URL}/sdapi/v1/img2img", json=payload, timeout=240)

    r.raise_for_status()
    data = r.json()

    # visszakapott base64 → kép mentése
    image_b64 = data["images"][0]
    image_bytes = base64.b64decode(image_b64)
    with open(out_path, "wb") as f:
        f.write(image_bytes)

    return out_path

