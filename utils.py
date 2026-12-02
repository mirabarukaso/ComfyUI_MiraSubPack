import torch
from contextlib import contextmanager
from comfy_api.latest import io

CAT = "Mira/SubPack/Utils"


def _unwrap_vae(vae):
    while isinstance(vae, SafeVAE):
        vae = vae._vae
    return vae


def _needs_fp16_acc_bypass():
    """Kitchen fp16_conv3d is Sm80+; sub-sm_80 with --fast fp16_accumulation aborts."""
    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability()
    return major < 8


@contextmanager
def safe_vae_context():
    """Keep Flux2 fused_norm, but skip kitchen fp16_conv3d on sub-sm_80 GPUs.

    Crash path: forward_fused -> strip_conv -> conv_weight (5-D when
    allow_fp16_accumulation) -> ck.fp16_conv3d (CUTLASS Sm80) -> CUDA 719 on
    sm_75. Clearing only allow_fp16_accumulation forces padded_conv to use
    torch.conv2d while fused_norm / forward_fused stay on (low VRAM peak).
    Clearing fused_norm as well would fall into the classic path (~4x estimate)
    and can OOM into auto-tiled decode on 8GB cards.
    No-op on sm_80+ or when the flag is already off.
    """
    if not _needs_fp16_acc_bypass():
        yield
        return

    mm = torch.backends.cuda.matmul
    if not getattr(mm, "allow_fp16_accumulation", False):
        yield
        return

    mm.allow_fp16_accumulation = False
    try:
        yield
    finally:
        mm.allow_fp16_accumulation = True


class SafeVAE:
    """Proxy VAE that wraps encode/decode (and tiled variants) with safe_vae_context.

    Impact Pack FaceDetailer / Detailer call stock nodes.VAEEncode or vae.decode
    internally, so graph-level VAEEncode_MiraSubPack rewrites never see them.
    Routing the VAE socket through this proxy covers those in-process calls
    without forking Impact Pack.
    """

    __slots__ = ("_vae",)

    def __init__(self, vae):
        object.__setattr__(self, "_vae", _unwrap_vae(vae))

    def encode(self, *args, **kwargs):
        with safe_vae_context():
            return self._vae.encode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        with safe_vae_context():
            return self._vae.decode(*args, **kwargs)

    def encode_tiled(self, *args, **kwargs):
        with safe_vae_context():
            return self._vae.encode_tiled(*args, **kwargs)

    def decode_tiled(self, *args, **kwargs):
        with safe_vae_context():
            return self._vae.decode_tiled(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_vae"), name)

    def __setattr__(self, name, value):
        if name == "_vae":
            object.__setattr__(self, name, value)
            return
        setattr(object.__getattribute__(self, "_vae"), name, value)


def _encode_one(vae, pixels, mode, tile_size, overlap, temporal_size, temporal_overlap):
    if mode == "tiled":
        return vae.encode_tiled(
            pixels,
            tile_x=tile_size,
            tile_y=tile_size,
            overlap=overlap,
            tile_t=temporal_size,
            overlap_t=temporal_overlap,
        )
    return vae.encode(pixels)


def _decode_tiled_args(vae, tile_size, overlap, temporal_size, temporal_overlap):
    if tile_size < overlap * 4:
        overlap = tile_size // 4
    if temporal_size < temporal_overlap * 2:
        temporal_overlap = temporal_overlap // 2
    temporal_compression = vae.temporal_compression_decode()
    if temporal_compression is not None:
        temporal_size = max(2, temporal_size // temporal_compression)
        temporal_overlap = max(1, min(temporal_size // 2, temporal_overlap // temporal_compression))
    else:
        temporal_size = None
        temporal_overlap = None
    compression = vae.spacial_compression_decode()
    return (
        tile_size // compression,
        tile_size // compression,
        overlap // compression,
        temporal_size,
        temporal_overlap,
    )


def _decode_one(vae, latent, mode, tile_size, overlap, temporal_size, temporal_overlap):
    if mode == "tiled":
        tile_x, tile_y, ov, tile_t, overlap_t = _decode_tiled_args(
            vae, tile_size, overlap, temporal_size, temporal_overlap
        )
        images = vae.decode_tiled(
            latent,
            tile_x=tile_x,
            tile_y=tile_y,
            overlap=ov,
            tile_t=tile_t,
            overlap_t=overlap_t,
        )
    else:
        images = vae.decode(latent)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


class VAEEncode_Mira(io.ComfyNode):
    """
    Encode images to latent with batch VRAM optimization, safe fused-VAE bypass,
    and optional tiled encode.
    """
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VAEEncode_MiraSubPack",
            display_name="VAE Encode (Mira SubPack)",
            category=CAT,
            description=(
                "Encode images to latent. Batch>1 processes one image at a time. "
                "On sub-sm_80 GPUs, temporarily clears allow_fp16_accumulation so "
                "Flux2 fused VAE uses conv2d instead of kitchen fp16_conv3d. "
                "mode=tiled uses VAE encode_tiled."
            ),
            inputs=[
                io.Image.Input("pixels"),
                io.Vae.Input("vae"),
                io.Combo.Input(
                    "mode",
                    options=["direct", "tiled"],
                    default="direct",
                    tooltip="direct: vae.encode; tiled: vae.encode_tiled (lower VRAM peak).",
                ),
                io.Int.Input(
                    "tile_size",
                    default=512,
                    min=64,
                    max=4096,
                    step=64,
                    advanced=True,
                    tooltip="Pixel tile size for tiled encode.",
                ),
                io.Int.Input(
                    "overlap",
                    default=64,
                    min=0,
                    max=4096,
                    step=32,
                    advanced=True,
                    tooltip="Pixel overlap for tiled encode.",
                ),
                io.Int.Input(
                    "temporal_size",
                    default=64,
                    min=8,
                    max=4096,
                    step=4,
                    advanced=True,
                    tooltip="Video VAEs only: frames to encode at a time.",
                ),
                io.Int.Input(
                    "temporal_overlap",
                    default=8,
                    min=4,
                    max=4096,
                    step=4,
                    advanced=True,
                    tooltip="Video VAEs only: frame overlap.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="samples"),
            ],
        )

    @classmethod
    def execute(
        cls,
        pixels,
        vae,
        mode="direct",
        tile_size=512,
        overlap=64,
        temporal_size=64,
        temporal_overlap=8,
    ) -> io.NodeOutput:
        vae = _unwrap_vae(vae)
        batch_size = pixels.shape[0]

        with safe_vae_context():
            if batch_size == 1:
                latent = _encode_one(
                    vae, pixels, mode, tile_size, overlap, temporal_size, temporal_overlap
                )
                samples = latent["samples"] if isinstance(latent, dict) else latent
                return io.NodeOutput({"samples": samples})

            latent_list = []
            for i in range(batch_size):
                single_latent = _encode_one(
                    vae,
                    pixels[i : i + 1],
                    mode,
                    tile_size,
                    overlap,
                    temporal_size,
                    temporal_overlap,
                )
                samples = (
                    single_latent["samples"]
                    if isinstance(single_latent, dict)
                    else single_latent
                )
                latent_list.append(samples.cpu() if hasattr(samples, "cpu") else samples)

            combined = torch.cat(latent_list, dim=0)
            return io.NodeOutput({"samples": combined})


class VAEDecode_Mira(io.ComfyNode):
    """
    Decode latents to images with batch VRAM optimization, safe fused-VAE bypass,
    and optional tiled decode.
    """
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VAEDecode_MiraSubPack",
            display_name="VAE Decode (Mira SubPack)",
            category=CAT,
            description=(
                "Decode latents to images. Batch>1 processes one latent at a time. "
                "On sub-sm_80 GPUs, temporarily clears allow_fp16_accumulation so "
                "Flux2 fused VAE uses conv2d instead of kitchen fp16_conv3d. "
                "mode=tiled uses VAE decode_tiled."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.Combo.Input(
                    "mode",
                    options=["direct", "tiled"],
                    default="direct",
                    tooltip="direct: vae.decode; tiled: vae.decode_tiled (lower VRAM peak).",
                ),
                io.Int.Input(
                    "tile_size",
                    default=512,
                    min=64,
                    max=4096,
                    step=32,
                    advanced=True,
                    tooltip="Pixel tile size for tiled decode (divided by VAE compression).",
                ),
                io.Int.Input(
                    "overlap",
                    default=64,
                    min=0,
                    max=4096,
                    step=32,
                    advanced=True,
                    tooltip="Pixel overlap for tiled decode (divided by VAE compression).",
                ),
                io.Int.Input(
                    "temporal_size",
                    default=64,
                    min=8,
                    max=4096,
                    step=4,
                    advanced=True,
                    tooltip="Video VAEs only: frames to decode at a time.",
                ),
                io.Int.Input(
                    "temporal_overlap",
                    default=8,
                    min=4,
                    max=4096,
                    step=4,
                    advanced=True,
                    tooltip="Video VAEs only: frame overlap.",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
            ],
        )

    @classmethod
    def execute(
        cls,
        samples,
        vae,
        mode="direct",
        tile_size=512,
        overlap=64,
        temporal_size=64,
        temporal_overlap=8,
    ) -> io.NodeOutput:
        vae = _unwrap_vae(vae)
        latent = samples["samples"]
        if hasattr(latent, "is_nested") and latent.is_nested:
            latent = latent.unbind()[0]

        batch_size = latent.shape[0]

        with safe_vae_context():
            if batch_size == 1:
                images = _decode_one(
                    vae, latent, mode, tile_size, overlap, temporal_size, temporal_overlap
                )
                return io.NodeOutput(images)

            image_list = []
            for i in range(batch_size):
                single_image = _decode_one(
                    vae,
                    latent[i : i + 1],
                    mode,
                    tile_size,
                    overlap,
                    temporal_size,
                    temporal_overlap,
                )
                image_list.append(single_image.cpu())

            return io.NodeOutput(torch.cat(image_list, dim=0))


class VAESafePassthrough_Mira(io.ComfyNode):
    """
    VAE passthrough that returns a SafeVAE proxy. Place between a VAE loader and
    nodes that encode/decode internally (e.g. Impact FaceDetailer).
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VAESafePassthrough_MiraSubPack",
            display_name="VAE Safe Passthrough (Mira SubPack)",
            category=CAT,
            description=(
                "Pass-through VAE wrapper. encode/decode/encode_tiled/decode_tiled "
                "apply the same sub-sm_80 fp16_accumulation bypass as the Mira VAE nodes. "
                "Use when a node keeps the VAE socket and calls encode/decode inside "
                "(Impact Pack FaceDetailer), which graph VAEEncode_MiraSubPack cannot rewrite."
            ),
            inputs=[
                io.Vae.Input(
                    "vae",
                    tooltip="VAE to wrap. Output is a proxy; all other attributes forward.",
                ),
            ],
            outputs=[
                io.Vae.Output(display_name="vae"),
            ],
        )

    @classmethod
    def execute(cls, vae) -> io.NodeOutput:
        return io.NodeOutput(SafeVAE(vae) if not isinstance(vae, SafeVAE) else vae)
