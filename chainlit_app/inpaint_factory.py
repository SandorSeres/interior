import os
from inpaint_a1111 import run_a1111_inpaint
from inpaint_diffusers import run_diffusers_inpaint

def run_inpaint(init_image, mask_image, prompt, negative_prompt, out_path):
    backend = os.getenv("INPAINT_BACKEND", "a1111")
    if backend == "diffusers":
        return run_diffusers_inpaint(init_image, mask_image, prompt, negative_prompt, out_path)
    else:
        return run_a1111_inpaint(init_image, mask_image, prompt, negative_prompt, out_path)

