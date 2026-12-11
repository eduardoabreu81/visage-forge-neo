"""The UI preset's img2img defaults, on both of Forge Neo's preset systems.

Since Forge Neo's preset rewrite (Haoming02/sd-webui-forge-classic#1680) `opts.forge_preset` is
a preset's name ("Anima", "Z-Image-Turbo", or one of the user's own made in the Preset Editor),
and its values live in the preset: `modules_forge.main_entry.ALL_PRESETS[name].i2i`. Before it,
`opts.forge_preset` was the architecture ("anima", "zit") and the values were Settings options
named after it (`anima_i2i_sampler`, `anima_i2i_step`, ...).

Forge-independent but for `registry()`, which imports Forge only when called.
"""

from __future__ import annotations

FALLBACK = {"sampler": "Euler", "scheduler": "Simple", "steps": 20, "cfg": 7.0, "dcfg": 3.0}


def registry() -> dict | None:
    """Forge Neo's presets by name (`main_entry.ALL_PRESETS`), or None on a Forge Neo from before
    the preset rewrite."""
    try:
        from modules_forge import main_entry, presets
    except ImportError:
        return None
    if not hasattr(presets, "register_arch"):
        return None
    # main_entry rebinds ALL_PRESETS every time the UI is built (Reload UI): read it now
    return getattr(main_entry, "ALL_PRESETS", None) or {}


def img2img_defaults(opts, presets: dict | None) -> dict:
    """The current UI preset's img2img sampler, scheduler, steps, CFG and `dcfg`: the value of the
    slider Forge Neo labels "Distilled CFG Scale" for Flux and "Shift" for the flow models, which
    the refine passes on as `distilled_cfg_scale`.

    `presets` is `registry()`: with it, the values come from the selected preset; without it
    (older Forge Neo), from the Settings options named after the architecture.
    """
    name = getattr(opts, "forge_preset", "") or ""
    if presets is None:
        get = lambda option, default: getattr(opts, f"{name}_i2i_{option}", default)  # noqa: E731
        return {"sampler": get("sampler", FALLBACK["sampler"]), "scheduler": get("scheduler", FALLBACK["scheduler"]),
                "steps": get("step", FALLBACK["steps"]), "cfg": get("cfg", FALLBACK["cfg"]), "dcfg": get("dcfg", FALLBACK["dcfg"])}

    # an old architecture name left in the settings still finds a preset of that architecture
    preset = presets.get(name) or next((p for p in presets.values() if getattr(p, "arch", None) == name), None)
    i2i = getattr(preset, "i2i", None)
    if i2i is None:
        return dict(FALLBACK)
    # as Forge Neo's own preset change: Flux's distilled CFG, the shift for the others
    second = getattr(i2i, "dcfg" if preset.arch == "flux" else "shift", None)
    return {"sampler": i2i.sampler or FALLBACK["sampler"], "scheduler": i2i.scheduler or FALLBACK["scheduler"], "steps": i2i.step,
            "cfg": i2i.cfg, "dcfg": second if second is not None else FALLBACK["dcfg"]}
