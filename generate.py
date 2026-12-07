from pathlib import Path
import torch
from PIL import Image, ImageOps
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
import json

# White strokes on black background are expected by Scribble ControlNet.
def prepare_sketch(path):
    image = Image.open(path).convert("L")
    image = ImageOps.pad(image, (512, 512), color=255)
    return ImageOps.invert(image).convert("RGB")

prompts = {
    "building": ["photorealistic futuristic office building, glass and steel, daylight", "architectural watercolor of a futuristic building"],
    "car": ["photorealistic silver sports car, studio lighting, side view", "red futuristic sports car, cinematic concept art, side view"],
    "landscape": ["photorealistic wooden cabin beside a mountain lake, daylight", "oil painting of a mountain cabin beside a lake, sunset"]
}

def generate(root="."):
    root = Path(root)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime in Google Colab before running.")
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-scribble", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=controlnet, torch_dtype=torch.float16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    results = root / "results"
    results.mkdir(exist_ok=True)
    records = []
    for name, texts in prompts.items():
        sketch = prepare_sketch(root / "sketches" / (name + ".png"))
        for label, strength, prompt in [("A", 0.5, texts[0]), ("B", 1.0, texts[0]), ("C", 1.0, texts[1])]:
            generator = torch.Generator(device="cpu").manual_seed(42)
            output = pipe(prompt=prompt, image=sketch, controlnet_conditioning_scale=strength, num_inference_steps=30, guidance_scale=7.5, generator=generator, height=512, width=512)
            filename = name + "_" + label + ".png"
            output.images[0].save(results / filename)
            records.append(dict(sketch=name, experiment=label, strength=strength, prompt=prompt, seed=42, steps=30, guidance=7.5, file=filename, safety_flag=output.nsfw_content_detected))
            (results / "settings.json").write_text(json.dumps(records, indent=2))
            print("Saved", filename)

if __name__ == "__main__":
    generate()
