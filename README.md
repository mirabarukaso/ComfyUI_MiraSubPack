# ComfyUI_MiraSubPack
More test nodes for my [ComfyUI_Mira](https://github.com/mirabarukaso/ComfyUI_Mira)


## Image (Mira/SubPack)
- **Image Merge By Pixel Align** `ImageMergeByPixelAlign_MiraSubPack`: SIFT-align a patch onto a base image, exclude a background color from the patch, and blend with core coverage + edge feathering.

<img src="examples/ImageMergeByPixelAlign.png" width="600">

<img src="examples/ImageMergeByPixelAlign_workflow.png" width="600">


## Image Tiled Upscaler (Mira/SubPack/Image Tiled Upscaler)
Typical path: crop tiles -> VAE encode -> tiled KSampler (optional per-tile tagger text) -> VAE decode -> color correction -> overlapped merge.

- **Image Crop to Tiles** `ImageCropTiles_MiraSubPack`: Crop the image into overlapping tiles; outputs `mira_itu_pipeline` for merge nodes.
- **Image Crop to Tiles by Pixels** `ImageCropTilesByPixels_MiraSubPack`: Same as above, but tile size is derived from a max megapixels-per-tile budget.
- **Latent Upscale then Crop to Tiles** `LatentUpscaleAndCropTiles_MiraSubPack`: Upscale a latent (bislerp + optional variance matching), then split into overlapping tiles.
- **Mira ITU Pipeline Extract** `MiraITUPipelineExtract_MiraSubPack` / **Mira ITU Pipeline Combine** `MiraITUPipelineCombine_MiraSubPack`: Unpack or rebuild the `mira_itu_pipeline` tuple (full/tile size, overlap, feather rate, pixel alignment).
- **Tiled Image KSampler with Tagger** `ImageTiledKSamplerWithTagger_MiraSubPack`: Per-tile KSampler; one line of `tagger_text` per tile is appended to the positive prompt. `Normal` for SDXL/Z Image; `Reference` for Flux.2 with optional `ref_latents` + noise boost.
- **Overlapped Latent Merge** `OverlappedLatentMerge_MiraSubPack` / **Overlapped Image Merge** `OverlappedImageMerge_MiraSubPack`: Feather-weighted merge of tiled latents or images using pipeline geometry.
- **Tiled Image Color Correction** `TiledImageColorCorrection_MiraSubPack`: Match post-sampler tiles to pre-sampler reference tiles (histogram / LAB transfer, optional luminance + edge-preserving smooth).
- **Mira Image Upscale Calculator** `MiraImageUpscaleCalculator_MiraSubPack`: If the input exceeds a megapixel limit, downscale it and recompute the effective upscale factor.
- **Image Tiles to LLM** `ImageTilesToLLM_MiraSubPack`: Send each tile to an OpenAI-compatible API (e.g. llama.cpp `/v1`) and return newline-separated responses.

Examples: `examples/MiraITU_workflow.png`, `examples/MiraITU_sample.png`, `examples/MiraITU_FLUX2_workflow.png`, `examples/MiraITU_FLUX2_prebake_workflow.png`, `examples/MiraITU_FLUX2_sample.png`, `examples/MiraITU_Anima_workflow.png`.

<img src="examples/MiraITU_workflow.png" width="600">

<img src="examples/MiraITU_FLUX2_workflow.png" width="600">


## Kandinsky ImageSR (Mira/SubPack/ImageSR)
Fork of [Kandinsky ImageSR 2.0](https://github.com/kandinskylab/kandinsky-image-sr) with `dtype_mode` for GPUs without native bf16 (e.g. Titan RTX). Node ids use `_miraSubPack` so they can coexist with the official package.

- **Load Kandinsky ImageSR 2.0 (miraSubPack)** `LoadKandinskyImageSR_miraSubPack`: load a local Diffusers bundle (`model_index.json` + `transformer/` + `vae/`). Default model path: `F:\Kandinsky-ImageSR`.
- **Upscale with Kandinsky ImageSR 2.0 (miraSubPack)** `KandinskyImageSRUpscale_miraSubPack`: target `scale` 1.0..8.0 step 0.1. **Recommended: 1 / 2 / 4** (calibrated presets).
  - Single-pass (`pass_mode=single`, or `auto` when `scale ≤ 4`): pick smallest calibrated `F >= scale` (`1→x1`, `≤2→x2`, else `x4`) then resize; prefers **downscale-only** after SR.
  - Cascade (`pass_mode=auto` when `scale > 4`, or `pass_mode=cascade`): e.g. **6x → x2 then resize to 1.5x, then x4** (`mid = scale/4`, then x4). Avoids bicubic-upscaling past x4; costs two SR passes.
  - `resize_method`: `lanczos` (default) / `bicubic` / `bilinear` / `area` / `nearest-exact`. Creativity 0..8.
  - Progress: tile-level ComfyUI progress bar (cascade/batch accumulate across stages).

Loader fields:

- `dtype_mode`: `bf16` (official, needs native bf16 GPU), `fp32`, or `fp16_cast` (load fp32 then cast compute weights to fp16; keep modulation tables in fp32). On Titan RTX use `fp16_cast` or `fp32`.
- `transformer_weights`: leave **empty** for the normal full bundle in `model`. Optional path to a quantized transformer only (GGUF / INT8·W4A8 ConvRot / FP8); VAE still comes from `model`. Quantized weights currently require `dtype_mode=bf16`.
- `compile_vae_decoder` / `compile_vae_encoder` / `compile_dit`: optional `torch.compile` for repeated runs (first run pays compile cost). Decoder is usually the most useful; encoder may slightly change fine detail; dit compiles the repeated transformer blocks. Leave all off unless you are batching many images and know compile is stable in your env.
- `attention`: `native` (PyTorch SDPA) by default; `flash3` needs a supported Hopper GPU.

Requires `diffusers>=0.41.0` (+ `accelerate`) in the **same** Python env that launches ComfyUI (e.g. `F:\ComfyUI\venv-sage22`). See `requirements.txt`. Example workflow: `examples/Kandinsky_ImageSR_miraSubPack_preview.json`.

### Model layout (required)
Download the Diffusers bundle from Hugging Face [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) and keep this **exact** folder shape. The loader `model` field must point at the **bundle root** (the folder that contains `model_index.json`), not at `transformer/` or `vae/` alone.

Example (local path used in this pack):

```text
F:\Kandinsky-ImageSR\
  model_index.json
  transformer\
    config.json
    diffusion_pytorch_model.safetensors   # ~7.6 GB
  vae\
    config.json
    diffusion_pytorch_model.safetensors   # ~160 MB
```

Suggested download (pinned BF16 + baked modulation revision):

```bash
hf download kandinskylab/Kandinsky-ImageSR-2.0 \
  --revision 44f95143faaac940723baba66e82ad01e8f0cba7 \
  --include model_index.json --include "transformer/*" --include "vae/*" \
  --local-dir F:\Kandinsky-ImageSR
```

Do **not** flatten files into `ComfyUI/models/diffusion_models` as a single `.safetensors` without `model_index.json` / `transformer/` / `vae/` — that is not a Diffusers pipeline root and will not load as-is.

### ImageSR dtype benchmark (Titan RTX, sm75)
- GPU: Titan RTX (no native bf16). Env: `venv-sage22`, Python 3.12, torch 2.14.1+cu132, diffusers 0.43.0, native SDPA attention.
- Input: `examples/Kandinsky_ImageSR_fp16.png` (1088x768), creativity 4, local bundle `F:\Kandinsky-ImageSR`.
- 1 warmup + mean of 2 timed runs (model load excluded). Peak = `torch.cuda.max_memory_allocated` during the timed run.
- `bf16` refused on this GPU (same gate as the loader).

| dtype_mode | x2 s/image | x2 peak VRAM | x4 s/image | x4 peak VRAM |
|---|---:|---:|---:|---:|
| bf16 | n/a | n/a | n/a | n/a |
| fp32 | 28.9 | 18.3 GiB | 108.0 | 18.5 GiB |
| fp16_cast | 8.6 | 11.0 GiB | 33.5 | 11.2 GiB |

`fp16_cast` is ~3.4x faster than `fp32` here and saves ~7 GiB. Raw numbers: `examples/Kandinsky_ImageSR_bench.json`.

<img src="examples/Kandinsky_ImageSR_fp16.png" width="600">


## Utils (Mira/SubPack/Utils)
- **VAE Encode (Mira SubPack)** `VAEEncode_MiraSubPack`: Encode images to latent. Batch > 1 encodes one image at a time. On sub-sm_80 GPUs (e.g. TITAN RTX / 2070S), temporarily clears `allow_fp16_accumulation` around the call so Flux2 fused VAE uses `conv2d` instead of kitchen `fp16_conv3d` (avoids CUDA 719 with `--fast fp16_accumulation`) while keeping `fused_norm` for low VRAM. No-op on sm_80+. `mode`: `direct` or `tiled` (optional tile/overlap/temporal params).
- **VAE Decode (Mira SubPack)** `VAEDecode_MiraSubPack`: Decode latents to images with the same batch strategy, bypass, and `direct` / `tiled` switch.
- **VAE Safe Passthrough (Mira SubPack)** `VAESafePassthrough_MiraSubPack`: VAE → VAE proxy. Wraps `encode` / `decode` / `encode_tiled` / `decode_tiled` with the same bypass. Use when a node keeps the VAE socket and encodes/decodes **inside** Python (Impact Pack `FaceDetailer` → `utils.to_latent_image` / `vae.decode`), which graph rewrites of `VAEEncode`/`VAEDecode` cannot see. SAA Override VAE inserts this on FaceDetailer `vae` inputs.


## Model (Mira/SubPack/Model)
- **Sage FP16 Switch (Mira SubPack)** `SageFP16Switch_MiraSubPack`: place after the model loader. Sets this model's compute dtype to fp16 and (optional) casts attention q/k/v to fp16 for SageAttention. Per-model, no global patch; bypass to disable. Useful on GPUs without bf16 (e.g. Turing).
- **Load Diffusion Model FP16 Storage (Mira SubPack)** `UNETLoaderFP16Storage_MiraSubPack`: UNETLoader variant storing weights as fp16 (half VRAM of fp32).

### SageFP16Switch benchmark: MOSS-Image SFT, bf16 vs int8 (Titan RTX, sm75)
- GPU: Titan RTX (Turing sm75, no hardware bf16). Orig env: Python 3.13, torch 2.9.0+cu130, sageattention 2.2.0. Test venvs: torch 2.14.1+cu132, triton-windows 3.2, with sageattention 1.0.6 or 2.2.0 (otherwise identical `pip freeze`).
- Workflow: MOSS-Image SFT + sft 4-step LoRA v2.0 + style LoRA, SkipLayerGuidance (single layer 22), Qwen3.5-9B int8 text encoder, flux2 VAE, 1024x1536, 6 steps, euler/simple, cfg 2.0.
- Seeds: 777 warm-up (discarded), timed on 2056035064 and 2056035065. s/image = mean server execution time of the 2 timed runs (model load excluded).
- LPIPS (AlexNet), mean of both seeds, vs **bf16 / default attention / orig env**. Sage rows use `SageFP16Switch_MiraSubPack` (compute_fp16 + sage_cast).

| Weights | Env / torch | Attention | Compute dtype | s/image | Speedup | LPIPS |
|---|---|---|---|---|---|---|
| bf16 | orig / 2.9.0 | default | fp32 (bf16 upcast) | 94.0 | 1.00x | baseline |
| bf16 | orig / 2.9.0 | `--use-pytorch-cross-attention` | fp32 | 94.5 | 0.99x | 0.0000 |
| bf16 | venv / 2.14.1 | sage 1.0.6 + switch | fp16 | 20.1 | 4.67x | 0.1856 |
| bf16 | venv / 2.14.1 | sage 2.2.0 + switch | fp16 | 19.7 | 4.77x | 0.1784 |
| bf16 | orig / 2.9.0 | sage 2.2.0 + switch | fp16 | 21.5 | 4.38x | 0.1902 |
| int8 | orig / 2.9.0 | default | fp32 (manual cast) | 18.2 | 5.16x | 0.2304 |
| int8 | orig / 2.9.0 | `--use-pytorch-cross-attention` | fp32 (manual cast) | 18.3 | 5.13x | 0.2304 |
| int8 | venv / 2.14.1 | sage 1.0.6 + switch | fp16 | 13.7 | 6.89x | 0.2440 |
| int8 | venv / 2.14.1 | sage 2.2.0 + switch | fp16 | 13.4 | 7.01x | 0.2197 |
| int8 | orig / 2.9.0 | sage 2.2.0 + switch | fp16 | 14.3 | 6.59x | 0.2378 |

Attention-only microbench (B1, H24, D128, fp16, 5x100 iters, mean ms of the first round; the second round was ~5% slower across all configs):

| Env / torch | sage | L=4608 | L=14336 | SDPA L=14336 |
|---|---|---|---|---|
| venv / 2.14.1 | 1.0.6 | 3.57 | 32.81 | 70.7 |
| venv / 2.14.1 | 2.2.0 | 3.47 | 31.24 | 72.3 |
| orig / 2.9.0 | 2.2.0 | 3.71 | 33.21 | 73.7 |

Notes:
- Default attention already resolves to PyTorch SDPA on this build, so "default" and `--use-pytorch-cross-attention` are the same path (identical images).
- sage 1.0.6 vs 2.2.0 speed gap comes from the env (torch 2.9.0 vs 2.14.1), not the sage version: in the same venv, sage 2.2.0 is ~3-5% faster attention-only and ~2% faster end-to-end than 1.0.6. Most of the orig-env deficit is probably outside attention (not isolated).
- sage 1.0.6 and 2.2.0 do not produce identical images on sm75 (LPIPS ~0.18-0.21 between the two versions), so their Triton kernels are not numerically the same.
- The sage 2.2.0 venv uses the Python/Triton sources of a local 2.2.0 build with the CUDA extension stubbed out (only the Triton path is used on sm75).
- int8 is much faster than bf16 here likely because the int8 weights avoid the full fp32 matmul path, but this was not profiled.
- No sage failures or fallbacks; the switch confirmed fp16 q/k/v in all sage runs.

<img src="examples/SageFP16Switch_MOSS_sft_benchmark.jpg" width="1000">

### SageFP16Switch benchmark: Qwen-Image 2.1, Q8_0 GGUF (Titan RTX, sm75)
- GPU: Titan RTX (sm75). Env: Python 3.12, torch 2.14.1+cu132, triton-windows 3.2, sageattention 2.2.0 (Triton path).
- Workflow: `qwen-image-2.1-UC-Q8_0.gguf` -> [dtype node] -> QwenImage21Cache -> KSampler (euler/simple, 25 steps, cfg 1.0), 1024x1024, Qwen3-VL 8B int8 text encoder.
- Seeds: 1 warm-up (discarded), timed on 3 seeds. s/image = mean server execution time (model load excluded). LPIPS (AlexNet) vs the native run of the same seed.
- `--fast fp16_accumulation fp8_matrix_mult cublas_ops` (cuDNN autotune off). Fresh server per row.

| Node | Attention | Compute dtype | s/image | Speedup | LPIPS |
|---|---|---|---|---|---|
| none (native) | default (SDPA) | fp32 (bf16 weights, manual cast) | 143.4 | 1.00x | baseline |
| ModelComputeDtype fp16 | sage 2.2 | fp16 | 24.2 | 5.94x | 0.0568 |
| ModelComputeDtype fp16 | `--use-pytorch-cross-attention` | fp16 | 30.1 | 4.77x | 0.0378 |
| `SageFP16Switch` (fp16 + sage_cast) | sage 2.2 | fp16 | 26.2 | 5.48x | 0.0568 |
| `SageFP16Switch` (fp16 only) | `--use-pytorch-cross-attention` | fp16 | 30.2 | 4.76x | 0.0378 |

Notes:
- Without a dtype node, Qwen-Image 2.1 runs in fp32 on Turing (~143 s/image).
- No NaN or black images in fp16 with this workflow.
- ComfyUI's `ModelComputeDtype` (fp16) and `SageFP16Switch` give pixel-identical images at the same speed. Interleaved on one server (sage, 2 seeds per round), mean s/image: ModelComputeDtype 27.0 / 27.0 / 27.0, + SageFP16Switch 27.0 / 27.0 / 26.4. The 24.2 vs 26.2 gap in the table is between-session variance (separate servers vary by about +-10%), not node overhead.
- The switch's extra value is the q/k/v cast for models whose attention inputs are not fp16; for Qwen-Image 2.1 the core node is enough.
- sage 2.2 vs PyTorch attention (both fp16): roughly 20% faster (approximate, measured in separate sessions), LPIPS 0.057 vs 0.038 against the fp32 native output.
- Fixed: `SageFP16Switch` could skip the fp16 switch (and run in fp32) when another dtype patch such as `ModelComputeDtype` had been loaded earlier on the same server, because it read the shared model's `manual_cast_dtype`. It now always applies fp16 when `compute_fp16` is on.

<img src="examples/SageFP16Switch_QwenImage21_benchmark.jpg" width="1000">
