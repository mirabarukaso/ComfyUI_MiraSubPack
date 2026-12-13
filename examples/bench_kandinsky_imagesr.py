"""Benchmark Kandinsky ImageSR dtype modes (bf16 / fp32 / fp16_cast) at x2 and x4."""

from __future__ import annotations

import gc
import json
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(r"F:\Kandinsky-ImageSR")
IMAGE = ROOT / "examples" / "Kandinsky_ImageSR_fp16.png"
OUT_JSON = ROOT / "examples" / "Kandinsky_ImageSR_bench.json"
CREATIVITY = 4
WARMUP = 1
TIMED = 2


def ensure_runtime() -> None:
    name = "kandinsky_image_sr"
    if name in sys.modules:
        return
    package_dir = ROOT / name
    spec = spec_from_file_location(
        name, package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {package_dir}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def cast_transformer_compute_dtype(transformer: torch.nn.Module, dtype: torch.dtype) -> None:
    keep = list(getattr(transformer, "_keep_in_fp32_modules", ()))
    for name, param in transformer.named_parameters():
        if not param.is_floating_point() or any(k in name.split(".") for k in keep):
            continue
        param.data = param.data.to(dtype=dtype)
    for name, buf in transformer.named_buffers():
        if not torch.is_floating_point(buf) or any(k in name.split(".") for k in keep):
            continue
        buf.data = buf.data.to(dtype=dtype)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_mib() -> float:
    return torch.cuda.max_memory_allocated() / (1024**2)


def reset_peak() -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        sync()


def load_pipe(dtype_mode: str, device: torch.device):
    from kandinsky_image_sr import KandinskyImageSRPipeline
    from kandinsky_image_sr.attention import AttentionBackend, configure_attention

    if dtype_mode == "bf16":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("native bf16 unsupported on this GPU")
        pipe = KandinskyImageSRPipeline.from_pretrained(str(MODEL), dtype=torch.bfloat16)
    else:
        pipe = KandinskyImageSRPipeline.from_pretrained(str(MODEL), dtype=torch.float32)
        if dtype_mode == "fp16_cast":
            cast_transformer_compute_dtype(pipe.transformer, torch.float16)
            pipe.vae.to(dtype=torch.float16)
    configure_attention(pipe.transformer, AttentionBackend.NATIVE, device)
    pipe.to(device)
    pipe.transformer.eval()
    pipe.vae.eval()
    return pipe


def run_once(pipe, image: Image.Image, scale: int) -> None:
    _ = pipe(image, upscale_factor=scale, creativity=CREATIVITY, output_type="pt")


def bench_one(dtype_mode: str, scale: int, image: Image.Image, device: torch.device) -> dict:
    print(f"\n=== {dtype_mode} x{scale} ===", flush=True)
    free_cuda()
    reset_peak()
    t0 = time.perf_counter()
    pipe = load_pipe(dtype_mode, device)
    sync()
    load_s = time.perf_counter() - t0
    load_peak = peak_mib()
    print(f"  load {load_s:.2f}s peak_after_load={load_peak:.0f} MiB", flush=True)

    for i in range(WARMUP):
        reset_peak()
        t0 = time.perf_counter()
        run_once(pipe, image, scale)
        sync()
        print(f"  warmup[{i}] {time.perf_counter() - t0:.2f}s peak={peak_mib():.0f} MiB", flush=True)

    times = []
    peaks = []
    for i in range(TIMED):
        reset_peak()
        t0 = time.perf_counter()
        run_once(pipe, image, scale)
        sync()
        dt = time.perf_counter() - t0
        pk = peak_mib()
        times.append(dt)
        peaks.append(pk)
        print(f"  timed[{i}] {dt:.2f}s peak={pk:.0f} MiB", flush=True)

    del pipe
    free_cuda()
    return {
        "dtype_mode": dtype_mode,
        "scale": scale,
        "load_s": round(load_s, 3),
        "load_peak_mib": round(load_peak, 1),
        "warmup": WARMUP,
        "timed_runs": TIMED,
        "times_s": [round(t, 3) for t in times],
        "mean_s": round(sum(times) / len(times), 3),
        "peak_mib": [round(p, 1) for p in peaks],
        "mean_peak_mib": round(sum(peaks) / len(peaks), 1),
        "max_peak_mib": round(max(peaks), 1),
        "ok": True,
        "error": None,
    }


def main() -> int:
    ensure_runtime()
    if not IMAGE.is_file():
        raise SystemExit(f"missing image: {IMAGE}")
    if not MODEL.is_dir():
        raise SystemExit(f"missing model: {MODEL}")
    device = torch.device("cuda")
    image = Image.open(IMAGE).convert("RGB")
    print(
        f"GPU={torch.cuda.get_device_name(0)} "
        f"bf16_native={torch.cuda.is_bf16_supported(including_emulation=False)} "
        f"image={image.size} model={MODEL}",
        flush=True,
    )

    results = []
    for dtype_mode in ("bf16", "fp32", "fp16_cast"):
        for scale in (2, 4):
            try:
                results.append(bench_one(dtype_mode, scale, image, device))
            except Exception as exc:
                print(f"  FAIL {dtype_mode} x{scale}: {exc}", flush=True)
                results.append(
                    {
                        "dtype_mode": dtype_mode,
                        "scale": scale,
                        "ok": False,
                        "error": str(exc),
                    }
                )
                free_cuda()

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "bf16_native": bool(torch.cuda.is_bf16_supported(including_emulation=False)),
        "torch": torch.__version__,
        "image": str(IMAGE),
        "image_size": list(image.size),
        "model": str(MODEL),
        "creativity": CREATIVITY,
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}", flush=True)
    for row in results:
        if row.get("ok"):
            print(
                f"{row['dtype_mode']:10} x{row['scale']}  "
                f"mean={row['mean_s']:.2f}s  peak={row['max_peak_mib']:.0f} MiB"
            )
        else:
            print(f"{row['dtype_mode']:10} x{row['scale']}  FAIL: {row['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
