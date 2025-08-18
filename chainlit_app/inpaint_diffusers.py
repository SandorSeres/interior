from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel
import torch
from PIL import Image

def run_diffusers_inpaint(init_image: str, mask_image: str, prompt: str, negative_prompt: str, out_path: str):
    controlnet = ControlNetModel.from_pretrained("lllyasviel/control_v11p_sd15_inpaint")
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16
    ).to("cuda")

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=Image.open(init_image).convert("RGB"),
        mask_image=Image.open(mask_image).convert("RGB"),
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0]

    image.save(out_path)
    return out_path

