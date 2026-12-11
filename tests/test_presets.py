"""The UI preset's img2img defaults on both Forge Neo preset systems, with stand-ins for Forge."""

import os
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib_visage import presets  # noqa: E402

FORGE = ("modules_forge", "modules_forge.presets", "modules_forge.main_entry")


# Forge Neo's own dataclasses since the preset rewrite (modules_forge/presets.py)
@dataclass
class Sampling:
    sampler: str
    scheduler: str
    step: int
    cfg: float
    width: int = 0
    height: int = 0
    batch_size: int = 1
    dcfg: float = 1.0
    shift: float = 1.0


@dataclass
class Preset:
    name: str
    arch: str
    i2i: Sampling


ANIMA = Preset("Anima", "anima", Sampling("ER SDE", "Beta", 32, 4.0, shift=3.0))
ANIMA_FAST = Preset("Anima Fast", "anima", Sampling("Euler", "Simple", 12, 3.5, shift=2.0))
FLUX = Preset("Flux.1-Dev", "flux", Sampling("Euler", "Beta", 20, 1.0, dcfg=3.5, shift=9.0))
REGISTRY = {p.name: p for p in (ANIMA, ANIMA_FAST, FLUX)}


@pytest.fixture
def forge():
    """Installs stand-in modules_forge modules; `registry` gives them the preset rewrite's register_arch."""
    saved = {name: sys.modules.get(name) for name in FORGE}

    def install(registry, all_presets=None):
        package = types.ModuleType("modules_forge")
        package.__path__ = []
        presets_module = types.ModuleType("modules_forge.presets")
        if registry:
            presets_module.register_arch = lambda arch, preset: None
        main_entry = types.ModuleType("modules_forge.main_entry")
        main_entry.ALL_PRESETS = all_presets or {}
        package.presets, package.main_entry = presets_module, main_entry
        sys.modules.update(zip(FORGE, (package, presets_module, main_entry)))
        return main_entry

    yield install
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def test_registry_on_the_preset_rewrite(forge):
    main_entry = forge(True, REGISTRY)
    assert presets.registry() is REGISTRY
    main_entry.ALL_PRESETS = {"Anima": ANIMA}  # Reload UI rebinds it
    assert presets.registry() == {"Anima": ANIMA}


def test_no_registry_on_an_older_forge_neo(forge):
    forge(False, REGISTRY)
    assert presets.registry() is None


def test_no_registry_without_forge(forge):
    for name in FORGE:
        sys.modules[name] = None  # the import fails
    assert presets.registry() is None


def test_the_selected_preset_by_name():
    opts = SimpleNamespace(forge_preset="Anima Fast")
    assert presets.img2img_defaults(opts, REGISTRY) == {"sampler": "Euler", "scheduler": "Simple", "steps": 12, "cfg": 3.5, "dcfg": 2.0}
    opts.forge_preset = "Anima"
    assert presets.img2img_defaults(opts, REGISTRY) == {"sampler": "ER SDE", "scheduler": "Beta", "steps": 32, "cfg": 4.0, "dcfg": 3.0}


def test_flux_takes_its_distilled_cfg_and_the_others_their_shift():
    assert presets.img2img_defaults(SimpleNamespace(forge_preset="Flux.1-Dev"), REGISTRY)["dcfg"] == 3.5
    assert presets.img2img_defaults(SimpleNamespace(forge_preset="Anima"), REGISTRY)["dcfg"] == 3.0


def test_an_architecture_name_left_in_the_settings_finds_a_preset_of_it():
    assert presets.img2img_defaults(SimpleNamespace(forge_preset="flux"), REGISTRY)["steps"] == 20


def test_an_unknown_preset_falls_back():
    assert presets.img2img_defaults(SimpleNamespace(forge_preset="Gone"), REGISTRY) == presets.FALLBACK
    assert presets.img2img_defaults(SimpleNamespace(), {}) == presets.FALLBACK


def test_older_forge_neo_reads_the_options_named_after_the_architecture():
    opts = SimpleNamespace(forge_preset="anima", anima_i2i_sampler="ER SDE", anima_i2i_scheduler="Beta", anima_i2i_step=32,
                           anima_i2i_cfg=4.0, anima_i2i_dcfg=3.0, zit_i2i_step=9)
    assert presets.img2img_defaults(opts, None) == {"sampler": "ER SDE", "scheduler": "Beta", "steps": 32, "cfg": 4.0, "dcfg": 3.0}
    assert presets.img2img_defaults(SimpleNamespace(forge_preset="sd"), None) == presets.FALLBACK
