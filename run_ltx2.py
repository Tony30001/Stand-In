# -*- coding: utf-8 -*-
import torch
from diffusers import DiffusionPipeline
from diffusers.utils import load_image, export_to_video

# Path to your local model
model_path = "/home/zdmaogroup/liuzhike/models/LTX-2-19b/"

pipe = DiffusionPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    local_files_only=True
).to("cuda")

# Enable CPU offload to save VRAM
pipe.enable_sequential_cpu_offload()

# Load the first frame image
image = load_image("/home/zdmaogroup/liuzhike/ACM-MM/Stand-In/test/input/first_frame.png")

prompt = "The girl starts walking into the distance, looking around, gentle breeze blowing her dress."

# Image-to-video generation
video = pipe(
    image=image,
    prompt=prompt,
    width=768,
    height=512,
    num_frames=49,             # must be 8n+1
    num_inference_steps=40,    # more steps = higher quality but slower
    guidance_scale=4.0,        # CFG strength
).frames[0]

export_to_video(video, "output_i2v.mp4")
print("Video generated: output_i2v.mp4")
