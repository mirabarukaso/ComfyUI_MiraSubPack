"""ComfyUI nodes for Kandinsky ImageSR 2.0 (miraSubPack)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from comfy import model_management, model_patcher, utils as comfy_utils
from comfy_api.latest import io
from packaging.version import Version


def _ensure_kandinsky_runtime() -> None:
    name = "kandinsky_image_sr"
    if name in sys.modules:
        return
    package_dir = Path(__file__).resolve().parent / name
    spec = spec_from_file_location(
        name, package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load bundled runtime from {package_dir}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise


_ensure_kandinsky_runtime()

from diffusers import __version__ as diffusers_version
from diffusers.models.attention_dispatch import attention_backend

from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.attention import AttentionBackend, configure_attention

DEFAULT_MODEL = r"F:\Kandinsky-ImageSR"
DTYPE_MODES = ("bf16", "fp32", "fp16_cast")
CAT = "Mira/SubPack/ImageSR"
ImageSRModel = io.Custom("KANDINSKY_IMAGESR_MODEL_miraSubPack")


@dataclass(frozen=True)
class LoadedImageSR:
    pipeline: KandinskyImageSRPipeline
    patcher: model_patcher.ModelPatcher


def _keep_fp32_name(name: str, keep: list[str]) -> bool:
    return any(key in name.split(".") for key in keep)


def cast_transformer_compute_dtype(transformer: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast floating params/buffers to `dtype`, preserving `_keep_in_fp32_modules`."""
    keep = list(getattr(transformer, "_keep_in_fp32_modules", ()))
    for name, param in transformer.named_parameters():
        if not param.is_floating_point() or _keep_fp32_name(name, keep):
            continue
        param.data = param.data.to(dtype=dtype)
    for name, buf in transformer.named_buffers():
        if not torch.is_floating_point(buf) or _keep_fp32_name(name, keep):
            continue
        buf.data = buf.data.to(dtype=dtype)


class LoadKandinskyImageSR(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LoadKandinskyImageSR_miraSubPack",
            display_name="Load Kandinsky ImageSR 2.0 (miraSubPack)",
            category=CAT,
            inputs=[
                io.String.Input("model", default=DEFAULT_MODEL, tooltip="Hugging Face model ID or local Diffusers bundle"),
                io.String.Input(
                    "transformer_weights",
                    default="",
                    tooltip="Optional ImageSR GGUF, INT8/W4A8 ConvRot or FP8 transformer",
                ),
                io.Combo.Input(
                    "dtype_mode",
                    options=list(DTYPE_MODES),
                    default="fp16_cast",
                    tooltip="bf16: official path. fp32: full float32. fp16_cast: load fp32 then cast compute weights to fp16",
                ),
                io.Boolean.Input("compile_vae_decoder", default=False, tooltip="Compile the decoder on the first run"),
                io.Boolean.Input(
                    "compile_vae_encoder",
                    default=False,
                    optional=True,
                    tooltip="Compile the VAE encoder on the first run",
                ),
                io.Boolean.Input(
                    "compile_dit", default=False, optional=True, tooltip="Compile the repeated transformer blocks"
                ),
                io.Combo.Input(
                    "attention",
                    options=[backend.value for backend in AttentionBackend],
                    default=AttentionBackend.NATIVE.value,
                    optional=True,
                    tooltip="PyTorch SDPA by default. Select FlashAttention-3 on a supported Hopper GPU",
                ),
            ],
            outputs=[ImageSRModel.Output("imagesr_model")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(
        cls,
        model: str,
        transformer_weights: str,
        dtype_mode: str = "fp16_cast",
        compile_vae_decoder: bool = False,
        compile_vae_encoder: bool = False,
        compile_dit: bool = False,
        attention: str = AttentionBackend.NATIVE.value,
    ) -> io.NodeOutput:
        if Version(diffusers_version) < Version("0.41.0"):
            raise RuntimeError(
                f"Kandinsky ImageSR requires Diffusers 0.41.0 or newer (found {diffusers_version}). "
                "Update Diffusers in ComfyUI's Python environment, then restart ComfyUI."
            )
        if dtype_mode not in DTYPE_MODES:
            raise ValueError(f"dtype_mode must be one of {DTYPE_MODES}, got {dtype_mode!r}")
        device = model_management.get_torch_device()
        if device.type != "cuda":
            raise ValueError("Kandinsky ImageSR currently requires a CUDA device.")
        if dtype_mode == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError(
                f"Kandinsky ImageSR bf16 mode requires native bfloat16 on {torch.cuda.get_device_name(device)}."
            )
        model = model.strip()
        weights = transformer_weights.strip()
        if weights:
            if dtype_mode != "bf16":
                raise ValueError("Quantized transformer_weights are only supported with dtype_mode=bf16.")
            from kandinsky_image_sr.quantization import load_quantized_pipeline

            if Path(weights).is_dir():
                model_management.free_memory(12 << 30, device)
                pipe = load_quantized_pipeline(model, weights, device)
            else:
                pipe = load_quantized_pipeline(model, weights, "cpu")
        elif dtype_mode == "bf16":
            pipe = KandinskyImageSRPipeline.from_pretrained(model, dtype=torch.bfloat16)
        else:
            pipe = KandinskyImageSRPipeline.from_pretrained(model, dtype=torch.float32)
            if dtype_mode == "fp16_cast":
                cast_transformer_compute_dtype(pipe.transformer, torch.float16)
                pipe.vae.to(dtype=torch.float16)
        with attention_backend():
            configure_attention(pipe.transformer, AttentionBackend(attention), device)
        if compile_vae_decoder:
            pipe.compile_vae_decoder()
        if compile_vae_encoder:
            pipe.compile_vae_encoder()
        if compile_dit:
            pipe.compile_transformer_blocks()
        module = torch.nn.ModuleDict({"transformer": pipe.transformer, "vae": pipe.vae})
        patcher = model_patcher.ModelPatcher(module, load_device=device, offload_device=torch.device("cpu"))
        return io.NodeOutput(LoadedImageSR(pipe, patcher))


RESIZE_METHODS = ("lanczos", "bicubic", "bilinear", "area", "nearest-exact")
PASS_MODES = ("auto", "single", "cascade")


def pick_internal_upscale_factor(scale: float) -> int:
    """Pick calibrated ImageSR factor {1,2,4}, preferring F >= scale so post-resize is downscale-only."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if abs(scale - 1.0) <= 1e-6:
        return 1
    if scale <= 2.0:
        return 2
    return 4


def plan_upscale_stages(scale: float, pass_mode: str) -> list[tuple[int, float]]:
    """Return (sr_factor, cumulative_scale) stages from the original image.

    auto/cascade for scale > 4: first reach mid=scale/4, then x4
    (e.g. 6x -> x2 then resize to 1.5x, then x4 -> 6x). Keeps secondary resizes downscale-only.
    """
    if pass_mode not in PASS_MODES:
        raise ValueError(f"pass_mode must be one of {PASS_MODES}, got {pass_mode!r}")
    use_cascade = pass_mode == "cascade" or (pass_mode == "auto" and scale > 4.0)
    if use_cascade and scale > 4.0:
        mid = scale / 4.0
        return [(pick_internal_upscale_factor(mid), mid), (4, scale)]
    return [(pick_internal_upscale_factor(scale), scale)]


def resize_nhwc(image: torch.Tensor, height: int, width: int, method: str) -> torch.Tensor:
    """Resize Comfy NHWC image with the same helpers as core ImageScale."""
    if image.shape[1] == height and image.shape[2] == width:
        return image
    nchw = image.movedim(-1, 1)
    nchw = comfy_utils.common_upscale(nchw, width, height, method, crop="disabled")
    return nchw.movedim(1, -1).clamp(0.0, 1.0)


def count_tiles(height: int, width: int, factor: int, tile_size: int = 1024, overlap: float = 0.25) -> int:
    """Match KandinskyImageSRPipeline tiling math for progress totals."""
    from kandinsky_image_sr.tiling import tile_positions

    lq_tile = tile_size // factor
    padded_h = max(height, lq_tile)
    padded_w = max(width, lq_tile)
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    return len(tile_positions(padded_h, lq_tile, stride)) * len(tile_positions(padded_w, lq_tile, stride))


class KandinskyImageSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KandinskyImageSRUpscale_miraSubPack",
            display_name="Upscale with Kandinsky ImageSR 2.0 (miraSubPack)",
            category=CAT,
            inputs=[
                ImageSRModel.Input("imagesr_model"),
                io.Image.Input("image"),
                io.Float.Input(
                    "scale",
                    default=4.0,
                    min=1.0,
                    max=8.0,
                    step=0.1,
                    tooltip="Target scale 1.0..8.0. Prefer 1/2/4. auto cascade when scale > 4.",
                ),
                io.Combo.Input(
                    "resize_method",
                    options=list(RESIZE_METHODS),
                    default="lanczos",
                    tooltip="Secondary resize after each SR pass. Unused when sizes already match.",
                ),
                io.Combo.Input(
                    "pass_mode",
                    options=list(PASS_MODES),
                    default="auto",
                    tooltip="auto: cascade when scale>4 (e.g. 6x = x2→1.5x then x4). single: one SR then resize. cascade: force two-pass when scale>4.",
                ),
                io.Int.Input("creativity", default=4, min=0, max=8),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(
        cls,
        imagesr_model: LoadedImageSR,
        image: torch.Tensor,
        scale: float,
        resize_method: str = "lanczos",
        pass_mode: str = "auto",
        creativity: int = 4,
    ) -> io.NodeOutput:
        scale = float(scale)
        if not 1.0 <= scale <= 8.0:
            raise ValueError(f"scale must be in [1.0, 8.0], got {scale}")
        if resize_method not in RESIZE_METHODS:
            raise ValueError(f"resize_method must be one of {RESIZE_METHODS}, got {resize_method!r}")
        stages = plan_upscale_stages(scale, pass_mode)
        for factor, _ in stages:
            if factor not in imagesr_model.pipeline.upscale_factors:
                raise ValueError(f"Choose a model bundle that supports internal x{factor}.")
        batch = image.shape[0]
        _, height, width, _ = image.shape
        # Peak canvas is the largest intermediate/final SR output among stages.
        peak_pixels = max(height * width * (factor**2) for factor, _ in stages)
        final_pixels = max(1, int(round(height * scale))) * max(1, int(round(width * scale)))
        memory_required = (4 << 30) + 32 * max(peak_pixels, final_pixels)
        model_management.load_models_gpu([imagesr_model.patcher], memory_required=memory_required, force_full_load=True)

        tile_size = int(getattr(imagesr_model.pipeline.config, "tile_size", 1024))
        overlap = float(getattr(imagesr_model.pipeline.config, "overlap", 0.25))
        stage_tile_counts: list[int] = []
        cur_h, cur_w = height, width
        for factor, cum_scale in stages:
            stage_tile_counts.append(count_tiles(cur_h, cur_w, factor, tile_size=tile_size, overlap=overlap))
            cur_h = max(1, int(round(height * cum_scale)))
            cur_w = max(1, int(round(width * cum_scale)))
        progress_total = max(1, sum(stage_tile_counts) * batch)
        pbar = comfy_utils.ProgressBar(progress_total)

        results = []
        progress_base = 0
        for item in image.unbind(0):
            model_management.throw_exception_if_processing_interrupted()
            current = item.unsqueeze(0)  # NHWC batch=1
            base_h, base_w = height, width
            for stage_index, (factor, cum_scale) in enumerate(stages):
                model_management.throw_exception_if_processing_interrupted()
                stage_total = stage_tile_counts[stage_index]
                stage_offset = progress_base

                def on_progress(done: int, total: int, _offset=stage_offset) -> None:
                    model_management.throw_exception_if_processing_interrupted()
                    pbar.update_absolute(_offset + done, total=progress_total)

                result = imagesr_model.pipeline(
                    current[0].movedim(-1, 0),
                    upscale_factor=factor,
                    creativity=creativity,
                    output_type="pt",
                    progress_callback=on_progress,
                )
                current = result.images.movedim(1, -1)
                target_h = max(1, int(round(base_h * cum_scale)))
                target_w = max(1, int(round(base_w * cum_scale)))
                current = resize_nhwc(current, target_h, target_w, resize_method)
                progress_base += stage_total
            results.append(current)
        pbar.update_absolute(progress_total)
        output = results[0] if len(results) == 1 else torch.cat(results, dim=0)
        return io.NodeOutput(output.to(model_management.intermediate_device()))
