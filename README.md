# Sketch-to-image generation
Muhammad Adil Shahid

## Run
Open `sketch_to_image.ipynb` in Google Colab, select a GPU runtime, and upload the project ZIP when prompted. Run all cells. Alternatively install `requirements.txt` in a CUDA-enabled Python environment and run `python generate.py` from this folder. Model downloads require internet access. In Colab, if preinstalled Gradio causes a dependency conflict, uninstall `gradio` and `gradio-client` before installing requirements, then restart the session.

## Method
ControlNet Scribble conditions the Stable Diffusion denoising process on inverted line drawings. A and B vary conditioning strength with the same prompt and seed; B and C vary the prompt with fixed strength. All runs use 512 x 512 pixels, 30 steps, guidance 7.5, seed 42. Exact outputs can vary across hardware and software versions.

## Sources and acknowledgement
- https://huggingface.co/lllyasviel/sd-controlnet-scribble
- https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- https://huggingface.co/docs/diffusers/
- https://arxiv.org/abs/2302.05543 (ControlNet)
- https://arxiv.org/abs/2112.10752 (Latent Diffusion)
- https://pytorch.org/ ; https://python-pillow.org/ ; https://matplotlib.org/

Sketches are original programmatically drawn line art created with AI assistance, not hand-drawn scans. ChatGPT assisted with sketches, code and documentation. No external sketch dataset was used. Nine generated images and their recorded settings are included in results/. Visual analysis is provided in the accompanying report. Exact GPU and installed package versions were not recorded. Review model licenses before redistribution.
