"""Glue between the Forge-independent core and Forge Neo (settings, paths, conversions, refine pass).

Only import this module from inside Forge.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from modules import paths, shared

from . import facemodel, models, ortenv, pipeline, presets, references, runtime

SECTION = ("visage", "Visage")

SWAPPERS = models.keys_of("swapper")
DETECTORS = models.keys_of("detector")
RESTORERS = ["none"] + models.keys_of("restorer")
OCCLUDERS = models.keys_of("occluder")
PARSERS = models.keys_of("parser")


# --- settings -------------------------------------------------------------------

def register_settings():
    import gradio as gr

    def add(key, default, label, component=None, component_args=None, info=None, onchange=None):
        opt = shared.OptionInfo(default, label, component, component_args, onchange=onchange, section=SECTION)
        if info:
            opt = opt.info(info)
        shared.opts.add_option(key, opt)

    add("visage_models_dir", "", "Models folder", info=f"empty = {os.path.join(paths.models_path, 'visage')}")
    add("visage_auto_download", True, "Download missing models automatically")
    add("visage_device", "CPU", "Device", gr.Radio, {"choices": list(runtime.DEVICES)}, onchange=apply_settings,
        info="CPU works everywhere and leaves the VRAM to the model. GPU is about 5x faster on an RTX 2070: "
             "Visage downloads its own onnxruntime GPU build into the extension folder (Forge's venv is not touched) "
             "and runs it in a separate process that uses a few hundred MB of VRAM")
    add("visage_unload_after", False, "Unload Visage models after every generation", info="frees VRAM at the cost of reload time")
    add("visage_report_similarity", True, "Print how closely each swapped face matches its source (ArcFace)")
    add("visage_save_original", False, "Also save the image before Visage processing (suffix -before-visage)")
    add("visage_sfw_mode", "off", "Optional SFW filter", gr.Dropdown, {"choices": ["off", "skip", "blur"]},
        info="off = no check (default) · skip = leave NSFW images untouched · blur = blur NSFW results. Models download only when enabled")
    add("visage_default_swapper", "hyperswap_1a_256", "Default swapper", gr.Dropdown, {"choices": SWAPPERS})


def apply_settings():
    models.set_models_dir(models_root())
    models.allow_download = bool(getattr(shared.opts, "visage_auto_download", True))
    device = getattr(shared.opts, "visage_device", "CPU") or "CPU"
    package = gpu_package()
    runtime.configure(device, package)
    if runtime.device == "GPU" and package and not ortenv.installed("gpu", package):
        ortenv.install_in_background("gpu", package)  # ready for the next generation, not this click


def cuda_major() -> int | None:
    """CUDA major version PyTorch was built for, when it can see an NVIDIA GPU."""
    try:
        import torch

        if torch.cuda.is_available() and torch.version.cuda:
            return int(torch.version.cuda.split(".")[0])
    except Exception:
        pass
    return None


def gpu_package() -> str | None:
    """The onnxruntime GPU build Visage would use on this machine, or None without a usable GPU."""
    try:
        import torch

        if torch.cuda.is_available():
            rocm = bool(getattr(torch.version, "hip", None))
            return ortenv.gpu_package(nvidia=not rocm, cuda_major=cuda_major(), rocm=rocm)
    except Exception:
        pass
    if os.name == "nt" or sys.platform == "darwin":  # DirectML / CoreML need no torch GPU build
        return ortenv.gpu_package(nvidia=False, cuda_major=None)
    return None


def device_note() -> str | None:
    return runtime.note(nvidia=cuda_major() is not None)


def sfw_mode() -> str:
    mode = getattr(shared.opts, "visage_sfw_mode", "off") if hasattr(shared, "opts") else "off"
    return mode if mode in ("off", "skip", "blur") else "off"


def models_root() -> str:
    cmd = getattr(shared.cmd_opts, "visage_models_dir", None)
    opt = getattr(shared.opts, "visage_models_dir", "") if hasattr(shared, "opts") else ""
    return cmd or opt or os.path.join(paths.models_path, "visage")


def faces_dir() -> str:
    return os.path.join(models_root(), "faces")


def face_model_folders() -> list[str]:
    return [faces_dir(), os.path.join(paths.models_path, "reactor", "faces")]


def face_model_choices() -> list[str]:
    return list(facemodel.list_models(face_model_folders()))


def face_model_path(label: str) -> str | None:
    return facemodel.list_models(face_model_folders()).get(label)


# --- conversions ------------------------------------------------------------------

def to_rgb(value) -> np.ndarray | None:
    """Accept numpy / PIL / base64 / data-url / file path / gradio dicts and return RGB uint8."""
    if value is None:
        return None
    if isinstance(value, dict):  # gradio ImageEditor / file dicts
        value = value.get("composite") or value.get("image") or value.get("background") or value.get("path") or value.get("name")
        if value is None:
            return None
    if isinstance(value, Image.Image):
        return np.array(value.convert("RGB"))
    if isinstance(value, np.ndarray):
        arr = value
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return np.ascontiguousarray(arr.astype(np.uint8))
    if hasattr(value, "name") and isinstance(getattr(value, "name"), str):  # tempfile wrappers
        value = value.name
    if isinstance(value, str):
        if os.path.isfile(value):
            return np.array(Image.open(value).convert("RGB"))
        data = value.split(",", 1)[1] if value.startswith("data:") else value
        try:
            return np.array(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
        except Exception:
            return None
    return None


def to_base64(arr: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def fingerprint(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(str(p.shape).encode())
            h.update(p[::7, ::7].tobytes())
        else:
            h.update(repr(p).encode())
    return h.hexdigest()


# --- identities -------------------------------------------------------------------

_identity_cache: dict[str, list] = {}


def resolve_identities(source_type: str, source_image, source_files, face_model: str, source_indexes: str,
                       opts: pipeline.Options) -> tuple[list[facemodel.Identity], list[str]]:
    """Turn the UI source settings into identities (cached by content)."""
    notes: list[str] = []
    if source_type == "Face model":
        path = face_model_path(face_model) if face_model else None
        if not path:
            return [], [f"face model '{face_model}' not found"]
        return [facemodel.load(path)], notes

    from .analysis import parse_indexes

    indexes = parse_indexes(source_indexes) or [0]
    if source_type == "Multiple images":
        images = [to_rgb(f) for f in (source_files or [])]
        images = [i for i in images if i is not None]
        if not images:
            return [], ["no source images"]
        key = fingerprint("multi", indexes[0], opts.detector, *images)
        if key not in _identity_cache:
            ident, notes = pipeline.identity_from_images(images, opts, indexes[0])
            _identity_cache[key] = [ident] if ident else []
        return _identity_cache[key], notes

    image = to_rgb(source_image)
    if image is None:
        return [], ["no source image"]
    key = fingerprint("single", tuple(indexes), opts.detector, image)
    if key not in _identity_cache:
        idents, notes = pipeline.identities_from_image(image, indexes, opts)
        _identity_cache[key] = idents
    if len(_identity_cache) > 16:
        _identity_cache.pop(next(iter(_identity_cache)))
    return _identity_cache[key], notes


# --- refine pass (Forge only) ----------------------------------------------------------

def extend_mask_down(mask: np.ndarray, extend: float) -> np.ndarray:
    """Add an ellipse under each masked face, `extend` x its height below the jaw: room for a beard."""
    if extend <= 0:
        return mask
    out = mask.copy()
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    for x, y, w, h, _area in stats[1:count]:
        top, bottom = y + h * 0.5, y + h * (1 + extend)
        center = (int(x + w / 2), int((top + bottom) / 2))
        cv2.ellipse(out, center, (int(w * 0.46), int((bottom - top) / 2)), 0, 0, 360, 255, -1)
    return out


@dataclass
class RefineSettings:
    """What the nested refine img2img borrows from a generation (or, in Extras, from the picture)."""

    prompt: str
    negative_prompt: str
    seed: int
    subseed: int
    sampler_name: str
    scheduler: str | None
    steps: int
    cfg_scale: float
    distilled_cfg_scale: float
    outpath_samples: str
    outpath_grids: str
    editing: bool = False  # the generation is an edit with reference pictures: the refine keeps Forge's own handling


def refine_settings_from_p(p, index: int, steps: int, prompt: str, negative: str) -> RefineSettings:
    """Settings of image `index` of a txt2img / img2img job; panel prompt and steps win when set."""

    def pick(values, fallback):
        try:
            return values[index] if values else fallback
        except (IndexError, TypeError):
            return fallback

    return RefineSettings(
        prompt=prompt or pick(getattr(p, "all_prompts", None), p.prompt),
        negative_prompt=negative or pick(getattr(p, "all_negative_prompts", None), p.negative_prompt),
        seed=pick(getattr(p, "all_seeds", None), p.seed),
        subseed=pick(getattr(p, "all_subseeds", None), p.subseed),
        sampler_name=p.sampler_name,
        scheduler=getattr(p, "scheduler", None),
        steps=int(steps) if steps else p.steps,
        cfg_scale=p.cfg_scale,
        distilled_cfg_scale=getattr(p, "distilled_cfg_scale", 3.5),
        outpath_samples=p.outpath_samples,
        outpath_grids=p.outpath_grids,
        editing=references.in_use(shared.sd_model, references.forge_state()),
    )


def _preset_img2img_defaults() -> dict:
    """The current UI preset's img2img sampler, scheduler, steps and CFG (Forge Neo stores them per preset)."""
    return presets.img2img_defaults(shared.opts, presets.registry())


def picture_infotext(image: Image.Image) -> dict:
    """The generation parameters saved in a picture (PNG Info), parsed; {} when there are none."""
    try:
        from modules import images, infotext_utils

        text, _ = images.read_info_from_image(image)
        return infotext_utils.parse_generation_parameters(text) if text else {}
    except Exception as e:
        print(f"[Visage] could not read the picture's generation info: {e}")
        return {}


def refine_settings_for_picture(image: Image.Image, fields: dict) -> tuple[RefineSettings, dict]:
    """Settings for the Extras tab: panel fields, then the picture's generation info, then the preset."""
    from . import refine_args

    r = refine_args.resolve(fields, picture_infotext(image), _preset_img2img_defaults())
    outdir = shared.opts.outdir_samples or shared.opts.outdir_img2img_samples
    settings = RefineSettings(
        prompt=r["prompt"], negative_prompt=r["negative_prompt"], seed=r["seed"], subseed=-1,
        sampler_name=r["sampler_name"], scheduler=r["scheduler"], steps=r["steps"], cfg_scale=r["cfg_scale"],
        distilled_cfg_scale=r["distilled_cfg_scale"], outpath_samples=outdir, outpath_grids=outdir,
    )
    return settings, r["sources"]


def refine(settings: RefineSettings, image: Image.Image, face_mask: np.ndarray, denoise: float, padding: int,
           extend_down: float = 0.0) -> Image.Image:
    """Low-denoise inpaint of the swapped area with the loaded checkpoint, so the new face
    picks up the scene's lighting, grain and style. Runs a nested img2img with scripts disabled."""
    from modules.processing import StableDiffusionProcessingImg2Img, process_images

    mask = (cv2.dilate((face_mask > 0.15).astype(np.uint8) * 255, np.ones((9, 9), np.uint8)))
    if mask.max() == 0:
        return image
    mask = extend_mask_down(mask, extend_down)
    mask_img = Image.fromarray(mask, mode="L")

    from .refine_args import processing_kwargs

    # reForge has no distilled CFG setting: processing_kwargs leaves it out there
    i2i = StableDiffusionProcessingImg2Img(**processing_kwargs(StableDiffusionProcessingImg2Img, dict(
        sd_model=shared.sd_model,
        outpath_samples=settings.outpath_samples,
        outpath_grids=settings.outpath_grids,
        prompt=settings.prompt,
        negative_prompt=settings.negative_prompt,
        styles=[],
        seed=settings.seed,
        subseed=settings.subseed,
        subseed_strength=0,
        sampler_name=settings.sampler_name,
        scheduler=settings.scheduler,
        batch_size=1,
        n_iter=1,
        steps=int(settings.steps),
        cfg_scale=settings.cfg_scale,
        distilled_cfg_scale=settings.distilled_cfg_scale,
        width=image.width,
        height=image.height,
        restore_faces=False,
        tiling=False,
        do_not_save_samples=True,
        do_not_save_grid=True,
        init_images=[image],
        mask=mask_img,
        mask_blur=4,
        inpainting_fill=1,
        resize_mode=0,
        denoising_strength=float(denoise),
        inpaint_full_res=True,
        inpaint_full_res_padding=int(padding),
        inpainting_mask_invert=0,
        override_settings={},
    )))
    i2i.scripts = None
    i2i.script_args = []
    i2i._visage_nested = True
    try:
        with contextlib.nullcontext() if settings.editing else references.hidden(shared.sd_model, references.forge_state(), i2i):
            processed = process_images(i2i)
    finally:
        i2i.close()
    if processed is not None and processed.images:
        return processed.images[0]
    return image
