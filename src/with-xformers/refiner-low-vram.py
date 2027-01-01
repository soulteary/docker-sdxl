import gradio as gr
import torch
from diffusers import DiffusionPipeline
from xformers.ops import MemoryEfficientAttentionFlashAttentionOp

def gc():
    torch.cuda.max_memory_allocated(device="cuda")
    torch.cuda.empty_cache()

def get_base_pipeline():
    gc()
    pipe = DiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    ).to("cuda")
    pipe.enable_xformers_memory_efficient_attention(attention_op=MemoryEfficientAttentionFlashAttentionOp)
    pipe.vae.enable_xformers_memory_efficient_attention(attention_op=None)
    return pipe

def get_refiner_pipeline():
    gc()
    pipe = DiffusionPipeline.from_pretrained(
                "stabilityai/stable-diffusion-xl-refiner-1.0",
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
                local_files_only=True,
            ).to("cuda")
    pipe.enable_xformers_memory_efficient_attention(attention_op=MemoryEfficientAttentionFlashAttentionOp)
    pipe.vae.enable_xformers_memory_efficient_attention(attention_op=None)
    return pipe

def get_upscaler_pipeline():
    gc()
    pipe = DiffusionPipeline.from_pretrained(
        "stabilityai/sd-x2-latent-upscaler",
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
    ).to("cuda")
    pipe.enable_xformers_memory_efficient_attention(attention_op=MemoryEfficientAttentionFlashAttentionOp)
    pipe.vae.enable_xformers_memory_efficient_attention(attention_op=None)
    return pipe

def get_base_image(prompt, negative_prompt, width, height, scale, steps, seed):
    base_pipeline = get_base_pipeline()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return base_pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        width=width,
        height=height,
        guidance_scale=scale,
        num_images_per_prompt=1,
        generator=generator,
        output_type="pil", # latent
    ).images[0]

def imagine(prompt, negative_prompt, width, height, scale, steps, seed, upscaler):
    base_image = get_base_image(prompt, negative_prompt, width, height, scale, steps, seed)

    refiner_pipeline = get_refiner_pipeline()
    refiner_image = refiner_pipeline(prompt=prompt, negative_prompt=negative_prompt, image=base_image).images[0]

    images = []
    images.append(base_image)
    images.append(refiner_image)

    if upscaler == True:
        upscaler_pipeline = get_upscaler_pipeline()
        upscaler_image = upscaler_pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=refiner_image,
            num_inference_steps=5,
            guidance_scale=0,
        ).images[0]
        images.append(upscaler_image)

    gc()
    return images

demo = gr.Interface(
    fn=imagine,
    inputs=[
        gr.Textbox(label="prompt"),
        gr.Textbox(label="negative prompt"),
        gr.Slider(512, 1024, 768, step=128, label="width"),
        gr.Slider(512, 1024, 768, step=128, label="height"),
        gr.Slider(1, 15, 10, step=0.25, label="Guidance"),
        gr.Slider(25, maximum=100, value=50, step=25, label="Steps"),
        gr.Slider(minimum=1, step=1, maximum=999999999999999999, randomize=True, label="Seed"),
        gr.Checkbox(label="upscale"),
    ],
    outputs=gr.Gallery(label="Generated images (Origin / Refiner / Upscale)", show_label=True, columns=2, rows=2, object_fit="contain", height="auto"),
    flagging_mode="never",
    title="Stable Diffusion XL 1.0",
    description="<p style='text-align: center'>Gradio Demo for SDXL 1.0. You just need to enter the prompt in the text box and click generate. If you want to try some advanced usage, you can click example, and then click the generate button.</p> <p style='text-align: center'>source code: <a href='https://github.com/soulteary/docker-sdxl' target='_blank'>soulteary/docker-sdxl</a></p>",
    article="<p style='text-align: center'>written by: <a href='https://github.com/soulteary/' target='_blank'>@soulteary</a></p>",
    examples=[
        [
            "(masterpiece:1.1), (best quality:1.2),((illustration)), ((floating hair)), ((chromatic aberration)), ((caustic)), lens flare, dynamic angle, highres, original, extremely detailed wallpaper, official art, amazing, ultra-detailed, facing the lens,(1girl:1.1), ((hidden hands)), aqua eyes, (beautiful detailed eyes),(hazmat suit), bare legs,butterfly hair ornament,((frills)), ribbons, bowties, buttons, (((small breast))), ((huge clocks)), ((glass strips)), (floating glass fragments), ((colorful refraction)), (beautiful detailed sky), ((dark intense shadows)), ((cinematic lighting)), ((overexposure)), ruins, park, petals on liquid, overexposure, dark intense shadows, depth of field, ((sharp focus)), ((extremely detailed)), colorful, hdr",
            "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, artist name, bad feet, missing legs, realistic, parody, traditional media, poorly drawn eyes, huge breasts, malformed arm, long neck, ugly, poorly drawn pantie, bad face, poorly drawn pussy, bad thigh gap, extra legs, futa, long face, missing arms, extra arm, bad_prompt",
            768, 768, 10, 50, 395006712410501200,
        ],
        [
            "little girl, happy, blind box,  holographic, diamond luster, metallictexture, fluorescent, holographic,bright light,clay material, precision mechanical parts,close-upintensity,3d,ultra-detailed,C4D, octane rendering, Blender,8K, HD",
            "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, artist name, bad feet, missing legs, realistic, parody, traditional media, poorly drawn eyes, huge breasts, malformed arm, long neck, ugly, poorly drawn pantie, bad face, poorly drawn pussy, bad thigh gap, extra legs, futa, long face, missing arms, extra arm, bad_prompt",
            768, 768, 10, 50, 752032368735083500,
        ],
    ],
)
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
