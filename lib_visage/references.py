"""Keeps Forge Neo's reference (edit) mode out of the refine pass.

With "[Krea2] Enable Reference" on (and the Anima and Moss-Image options like it), Forge Neo hands every img2img input
to the model as a reference picture as well. That mode needs an edit LoRA; without one the result comes out smeared and
discoloured, and the refine is an img2img. So the refine hides the references from the model while it runs.

The options themselves stay untouched: changing them clears Forge's references, and for Moss-Image reloads the model.

Forge-independent but for `forge_state()`, which imports Forge only when called.
"""

from __future__ import annotations

from contextlib import contextmanager

# Forge's flags (backend.args.dynamic_args) of the models whose reference option "requires specific Edit LoRA". FLUX.2
# Klein and Qwen-Image-2.1 edit without a LoRA, and Kontext / Qwen-Image-Edit only edit: those are left as they are.
EDIT_LORA_MODELS = ("krea2", "anima", "moss")

# what the conditioning leaves in dynamic_args for the model to read
_DYNAMIC = ("ref_latents", "moss_reference_method", "moss_ref_kv")


def forge_state():
    """Forge Neo's `dynamic_args`, or None on a WebUI without it (reForge)."""
    try:
        from backend.args import dynamic_args
    except ImportError:
        return None
    return dynamic_args if hasattr(dynamic_args, "ref_latents") else None


def in_use(engine, state) -> bool:
    """Whether the generation running now is itself an edit with reference pictures."""
    return bool(state is not None and (state.ref_latents or getattr(engine, "ref_latents", None)))


@contextmanager
def hidden(engine, state, processing):
    """Run `processing` (the refine img2img) on `engine` without references, then put everything back.

    The refine also gets a prompt cache of its own: Forge's is shared, and a generation that finds its prompt there
    does not set its references again."""
    if state is None or not any(getattr(state, name, False) for name in EDIT_LORA_MODELS) or not hasattr(engine, "store_reference"):
        yield
        return

    dynamic = {name: getattr(state, name) for name in _DYNAMIC if hasattr(state, name)}
    ini_latent, ref_latents = getattr(engine, "ini_latent", None), getattr(engine, "ref_latents", None)
    for name in ("cached_c", "cached_uc"):
        if hasattr(processing, name):
            setattr(processing, name, [None] * len(getattr(processing, name)))
    # new lists, not .clear(): the saved ones have to keep their pictures
    for name in dynamic:
        setattr(state, name, [] if name == "ref_latents" else None)
    engine.ini_latent, engine.ref_latents = None, []
    engine.store_reference = lambda reference: None  # hides the class's method for this engine only
    try:
        yield
    finally:
        del engine.store_reference
        engine.ini_latent, engine.ref_latents = ini_latent, ref_latents
        for name, value in dynamic.items():
            setattr(state, name, value)
