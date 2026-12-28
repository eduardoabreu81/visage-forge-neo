"""The refine pass runs without Forge Neo's reference (edit) mode, with stand-ins for Forge's engine and dynamic_args."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_visage import references  # noqa: E402


class Engine:
    """The reference handling of Forge Neo's Krea 2 engine, with its option on."""

    def __init__(self, state):
        self.state, self.ini_latent, self.ref_latents = state, None, []

    def store_reference(self, reference):
        self.ini_latent = reference

    def encode_first_stage(self, picture):
        self.store_reference(picture)

    def get_learned_conditioning(self):
        found = [*self.ref_latents]
        if self.ini_latent is not None:
            found.insert(0, self.ini_latent)
            self.ini_latent = None
        if found:
            self.state.ref_latents = found
        else:
            self.state.ref_latents.clear()


def forge(**flags):
    state = NS(ref_latents=[], moss_reference_method=None, moss_ref_kv=None,
               **{"krea2": False, "anima": False, "moss": False, "klein": False, **flags})
    return Engine(state), state


def img2img(engine, picture):
    """What the model sees as references in an img2img."""
    engine.encode_first_stage(picture)
    engine.get_learned_conditioning()
    return list(engine.state.ref_latents)


def job():
    return NS(cached_c=["key", "cond", {}], cached_uc=["key", "uncond", {}])


@pytest.mark.parametrize("model", references.EDIT_LORA_MODELS)
def test_refine_sees_no_reference(model):
    engine, state = forge(**{model: True})
    assert img2img(engine, "face") == ["face"]  # the bug: the refine's own input becomes a reference
    state.ref_latents = []
    with references.hidden(engine, state, job()):
        assert img2img(engine, "face") == []
    assert state.ref_latents == [] and engine.ini_latent is None
    assert img2img(engine, "photo") == ["photo"]  # the next edit works as before


def test_references_and_prompt_cache_come_back():
    engine, state = forge(krea2=True)
    engine.ini_latent, engine.ref_latents = "input", ["stitched"]
    kept = state.ref_latents = ["input", "stitched"]
    state.moss_ref_kv = "kv"
    p = job()
    shared_cache = p.cached_c
    with references.hidden(engine, state, p):
        assert img2img(engine, "face") == [] and state.moss_ref_kv is None
        assert p.cached_c == [None, None, None] and p.cached_uc == [None, None, None]
        p.cached_c[0] = "refine"
    assert state.ref_latents is kept and kept == ["input", "stitched"] and state.moss_ref_kv == "kv"
    assert (engine.ini_latent, engine.ref_latents) == ("input", ["stitched"])
    assert shared_cache == ["key", "cond", {}]


def test_everything_comes_back_when_the_refine_fails():
    engine, state = forge(krea2=True)
    kept = state.ref_latents = ["input"]
    with pytest.raises(RuntimeError):
        with references.hidden(engine, state, job()):
            raise RuntimeError("out of memory")
    assert state.ref_latents is kept and "store_reference" not in vars(engine)


def test_other_models_and_webuis_are_left_alone():
    engine, state = forge(klein=True)
    p = job()
    with references.hidden(engine, state, p):
        assert img2img(engine, "face") == ["face"]
        assert p.cached_c == ["key", "cond", {}]
    with references.hidden(object(), None, p):  # reForge: no dynamic_args
        pass
    with references.hidden(object(), forge(krea2=True)[1], p):  # an engine without references
        pass


def test_in_use_only_for_an_edit():
    engine, state = forge(krea2=True)
    assert not references.in_use(engine, state) and not references.in_use(engine, None)
    engine.ref_latents = ["stitched"]
    assert references.in_use(engine, state)
    engine.ref_latents, state.ref_latents = [], ["input"]
    assert references.in_use(engine, state)
