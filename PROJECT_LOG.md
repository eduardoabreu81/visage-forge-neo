# PROJECT_LOG

## 2026-12-11 — the UI preset's img2img values on Forge Neo's new preset system

- Forge Neo PR #1680 (Haoming02/sd-webui-forge-classic) rewrote the presets: `opts.forge_preset` is now the preset's
  name ("Anima", "Z-Image-Turbo", or one made in the Preset Editor, Settings > System), several presets can share an
  architecture, and the per-arch Settings options (`{arch}_i2i_sampler`, `_scheduler`, `_step`, `_cfg`, `_dcfg`) are
  gone: the values are in `modules_forge.main_entry.ALL_PRESETS[name].i2i` (a `Sampling`).
- Extras refine on a picture without PNG Info read those options and so always fell back to Euler / Simple / 20 / 7.
- `lib_visage/presets.py`: `registry()` (ALL_PRESETS when `modules_forge.presets.register_arch` exists, else None) and
  `img2img_defaults(opts, registry)`. `dcfg` is what the refine passes as `distilled_cfg_scale`: `i2i.dcfg` for the
  `flux` architecture, `i2i.shift` for the others, as Forge's `_parse_cfg2`. A name not in the registry that is an
  architecture finds a preset of it; anything else gets the old fallbacks. Older Forge Neo: the old options, unchanged.
- Checked against the real post-PR `modules_forge/presets.py` + `presets/builtin.json` (Flux.1-Dev → Euler/Beta/20/1.0,
  dcfg 3.0; Z-Image-Turbo → Euler/Beta/9/1.0, shift 9.0).

## 2026-11-19 — 0.5.1, full Extras panel and refine skin texture (issue #2)

- Report (Blueblizard): faces that fill a 1920x1080 Flux picture come out blurry; detection size 1024, pixel boost
  4x and denoise did not help. Reproduced with MOSS turbo (no Flux on the test machine), face 1075 px tall, seed fixed.
  Measured inside the face box: Laplacian variance (sharpness) and ArcFace cosine to the source (identity).
- Findings: the original has 118 sharpness. Swaps stay low (swap models draw at 128–256 px), and restorers make it
  worse: GFPGAN 0.8 (the Extras default) 5.1, GPEN 512 + Face boost 8.8, GPEN 1024 + Face boost 26.1 (identity 0.708).
  Refine does not help: with "Swap again" on, the second swap brings the softness back. With it off, a 0.5 denoise is
  sharp (80) but the face drifts back to the original person (identity 0.26). A restored first swap also gives the
  refine no texture to start from.
- New: Refine → "Keep the refine's skin texture" (`refine_texture`, 0–1, default 0, appended to ARG_KEYS;
  `pipeline.keep_texture`). After the second swap, detail finer than 2 px (Gaussian high-pass) comes from the refined
  picture, and everything coarser comes from the swap, inside the face mask. With the option on, the first swap skips
  the restorer (`panel.first_pass_options`), and the second swap restores as usual. If the refine fails, the swap is
  redone with the restorer.
- Result at refine 0.45, texture 1: sharpness 75–77 with GFPGAN, GPEN 512 or GPEN 1024; identity 0.64 / 0.68 / 0.70
  (plain swap with the same restorer: 0.66 / 0.68 / 0.71). Evidence in `.local/bigface/`.
- Tested by copying the changed files into the desktop-casa extension, then restored with `git checkout` (that
  machine is otherwise updated only through GitHub).

## 2026-10-31 — 0.5.0, CPU by default, GPU in its own process

- Clean reinstall of the RTX 2070 Forge (Neo 2.31, torch 2.14.0+cu130): 0.4.0's `install.py` put `onnxruntime-gpu`
  1.31.1 into the venv at 18:06:18; 12 s later Forge's built-in ControlNet preprocessors installed insightface 2.1,
  which requires the CPU `onnxruntime`, and uv laid it over the same `onnxruntime/` package. CUDA was gone, both
  dist-infos stayed. This happens on every fresh NVIDIA install, so the 0.4.0 hint (two pip commands) was not a fix.
- Decision (Eduardo): Visage adapts to Forge and never touches the venv. Rejected: re-laying the GPU files with
  `--force-reinstall --no-deps` (still edits Forge's packages).
- Settings → Visage → Device (`visage_device`, CPU default / GPU) replaces `visage_provider`. CPU = venv onnxruntime in
  process (or `runtime/cpu` appended to `sys.path` when the venv has none). GPU = the venv's onnxruntime if it already
  has a GPU provider, else `runtime/gpu` (`pip install --no-deps --target`, chosen by `ortenv.gpu_package`) in
  `ortworker.py`, started with `python -I`, connected over a `multiprocessing.connection` pipe; `RemoteSession`
  mimics `run` / `get_inputs` / `get_outputs`. A separate process because only one `onnxruntime` module can exist
  per interpreter, and which one wins would depend on import order.
- The worker finds CUDA / cuDNN in `torch/lib` and `nvidia/*/{bin,lib}` without importing torch (PATH +
  `add_dll_directory`; LD_LIBRARY_PATH on Linux). Unload-all and switching to CPU end the worker.
- onnxruntime errors on a pt-BR Windows carry cp1252 text; pybind11 raises UnicodeDecodeError, so the worker decodes
  the bytes itself.
- Checked on the dev AMD machine (RX 7600M XT, onnxruntime-directml 1.24.4 in the worker, venv onnxruntime 1.26 CPU):
  retinaface / scrfd / yoloface / arcface match the CPU within 2e-4 and run 3–17x faster; unload ends the worker.
  Tests: 18 passed, 11 skipped, including a worker-vs-in-process comparison on arcface.
- **Not verified yet**: the CUDA worker on the RTX 2070 (VRAM cost of the extra context, swap time). Extensions on
  that machine are only updated through GitHub, never edited in place.

## 2026-10-18 — 0.4.0, NVIDIA GPU, emap reader, beard refine, new README examples

- Tested on a second machine: Forge Neo 2.30, Python 3.13.13, torch 2.13.0+cu130, RTX 2070 8 GB.
  Its venv had the CPU-only `onnxruntime` 1.30 (installed by uv on 2026-10-05, before Visage), so Visage ran on the CPU
  without saying so. Now `runtime.gpu_hint()` reports it at app start, in the Models tab and in `GET /visage/v1/models`
  (`gpu_hint`). After `pip uninstall onnxruntime` + `pip install "onnxruntime-gpu>=1.27"` (got 1.31.0): provider
  CUDAExecutionProvider, a warm swap 0.3–0.7 s against ~2.7 s on CPU, same identity scores.
- `install.py` pins the GPU build to torch's CUDA: `onnxruntime-gpu>=1.27` for cu13x, `<1.27` for cu12x
  (PyPI builds are CUDA 13 from 1.27 on). Forge PR #1561 drops `--onnxruntime-gpu`, so users cannot rely on that flag.
- `runtime._prepare_cuda()` calls `onnxruntime.preload_dlls()` once; inside Forge it logs
  "Skip loading CUDA and cuDNN DLLs since torch is imported" and reuses torch's DLLs.
- Bug: `import onnx` failed there (onnx 1.23 vs an older protobuf: no `google.protobuf.runtime_version`), so inswapper
  and ReSwapper could not run. `lib_visage/onnxread.py` reads the last graph initializer from the protobuf wire format
  directly; checked equal to `onnx.numpy_helper` on inswapper_128. `onnx` is no longer installed or imported.
- Refine: new `refine_extend_down` (appended to ARG_KEYS, infotext `Visage refine extend`). It adds an ellipse below the
  jaw to the inpaint mask. The swap crop ends at the chin, so a full source beard otherwise stops there; with 45,
  denoise 0.55 and the beard in the refine prompt, the beard covers the jaw (HyperSwap 1C, identity 0.77).
- Mask variants do not bring the beard over (blur, no model mask). HyperSwap 1C gives a fuller beard than 1A.
- Strength > 1 barely changes HyperSwap (±0.02 identity, visually the same).
- README examples redone with MOSS Image + 8-step turbo LoRA, sources that differ strongly from the targets (age, ethnicity),
  and a close-up row. Previous examples used look-alike faces and showed no visible change.
- Compared with abzaloff/sd-webui-reactor (real `swap_face`, defaults, CPU, isolated venv in `.local/reactor`, stubbed WebUI
  modules). Same ArcFace scoring for all: ReActor 0.85–0.88, Visage inswapper boost 2x 0.85–0.88, inswapper + boost +
  GFPGAN 0.83–0.86, HyperSwap 1A/1C + GFPGAN 0.72–0.80. That fork still imports insightface. Kept HyperSwap as the default
  (cleaner skin and eyes) and documented inswapper as the likeness option. The comparison is not in the README.
- Likeness guard (`Options.restore_guard`, ARG_KEYS `restore_guard`, infotext `Visage likeness guard`): after restoring a
  face, compare its ArcFace likeness with the unrestored swap; past the limit try visibility v, v/2, v/4, then 0.
  inswapper boost 2x + CodeFormer 1.0 on the 4 README pairs: drop 0.06–0.16 without it, within 0.02 with 0.02
  (visibility ended at 0.25–0.5). Costs about 0.5 s per face on the GPU.
- Hook order: Forge runs AlwaysVisible scripts in load order (extension folder name), not by `sorting_priority`, so
  sd-forge-dlss5 ran its `postprocess_image_after_composite` before Visage and the swapped face skipped DLSS
  (the `-before-visage` copy was already 1248x1536). Visage now swaps in `postprocess_image` when there is no inpaint
  mask (`p.image_mask` and `p.paste_to` are None) and an enabled extension that overrides that hook loads before it (checked per job, first script arg False = off); otherwise, and for inpainting, it keeps `postprocess_image_after_composite`.
  Re-tested: `-before-visage` is 832x1024, the final 1248x1536 has the swapped face, infotext has both extensions.
- Swappers do not carry bindis, piercings or moles (ArcFace ignores them). Use the refine prompt.
- Network note: `desktop-casa` sometimes resolves to an IPv6 link-local address that Forge (`--listen`, IPv4) does not
  answer, and requests hang. Use the IPv4 address.

## 2026-10-18 — 0.3.0, integrity, PNG info round-trip, X/Y/Z

- SHA-256 pinned for all 38 models (`lib_visage/hashes.py`), taken from the upstream Hugging Face LFS metadata.
  The 24 files already on disk all matched. Downloads are hashed while they stream, and a mismatch deletes the file.
  New "🔐 Verify downloaded models" button in the Models tab.
- Infotext is now structured: `Visage`, `Visage strength`, `Visage faces`, `Visage boost`, `Visage restorer`,
  `Visage restorer visibility`, `Visage refine`. `infotext_fields` restores them. Verified in the UI: pasting the
  parameters set every field (enabled, ghost_1_256, 0.8, 0, 2x, gfpgan_1.4, 0.6, refine on, 0.12).
- X/Y/Z axes (`scripts/visage_xyz.py`, registered on_before_ui, values on `p._visage_xyz`). Verified with a 2x2 grid
  through the API (HyperSwap/GHOST × strength 0.5/1.0), with the correct infotext in each cell.
  Note: axes that have choices read their values from the dropdown list, not from the text field.
  Seen in the grid: at strength 0.5, HyperSwap stays close to the target (0.03) while GHOST is halfway (0.54).
  How strength behaves depends on the model.
- Extras tab tested in the UI: 6 of 6 faces swapped, with GFPGAN, in 17.8 s on CPU.

## 2026-10-18 — 0.2.0, more swappers and an optional SFW filter

- New swappers: AlphaFace 256 (0.85), GHOST 1/2/3 256 (GHOST 1: 0.82), SimSwap 256 (0.70) and unofficial 512 (0.62),
  HiFiFace 256 unofficial (0.61, has a mask output). Numbers are identity similarity on the test set at 1x on CPU.
- CrossFace converters (ArcFace to GHOST / SimSwap / HiFiFace identity space) are a new model kind, `converter`.
  Verified: the converters and AlphaFace give the same result for a unit-norm input and for a raw (~23 norm) one,
  so identities stay unit vectors everywhere.
- Fix: the model-mask output is now picked by name (`mask`). GHOST returns feature maps as extra outputs.
- New templates: `arcface_112_v1` (SimSwap/GHOST) and `mtcnn_512` (HiFiFace).
- Optional SFW filter `lib_visage/safety.py`: 3 NSFW models vote and 2 of 3 are needed. Modes: off (default) / skip / blur.
  Settings → Visage → "Optional SFW filter". API: `options.sfw` overrides the setting per request. With the filter off,
  no safety model is loaded (there is a test for this). There were no false positives on the 10 ordinary test images.
  True positives were not tested on purpose (no NSFW test data).
- Version bumped to 0.2.0.

## 2026-10-18 — 0.1.1, validation round

- Tested in Forge through the API: batch size 2 (2 images × 2 faces), img2img (swap the generated image), and img2img with swap only on the input.
  The last one works, but at 0.3 denoise the turbo model redraws the faces, so the input swap mostly disappears. That is expected.
- **Bug found:** with turbo models, a refine at 0.25 denoise wipes out the identity (similarity 0.75 → 0.15; at 0.10 it stays 0.74).
  **Fix:** "Swap again after refining" (new arg `refine_reswap`, on by default) brings it back to 0.74 / 0.76 while keeping
  the refined lighting. The default refine denoise is now 0.15.
- New: per-face ArcFace similarity in the console (`visage_report_similarity`) and in `Result.similarity`.
- New: Source → "Show detected source faces" and Target → "Test on an image" (face indexes, "try swap"), using `lib_visage/preview.py`.
- Added `localizations/pt_BR.json`, then removed it: the UI stays English-only, like the other extensions.
- Note: Forge replaces `print` with a tqdm logging handler, so lines printed right after a nested process_images can
  be missing from a redirected console log. The code still runs; this was verified with a file probe.

## 2026-10-18 — 0.1.0, first build

**Context.** A community request (tusharbhutt, on GitHub) asked for a ReActor that works with Forge Neo.
Research showed:
- `sd-webui-reactor` has not changed since Jan 2025, pins `insightface==0.7.3` (cp310 wheel only) and breaks on Neo (Py 3.13, numpy 2);
- Forge issue #856: ReActor swaps onnxruntime-gpu for CPU onnxruntime on every boot;
- issue #1461: ReActor's install.py uses `pkg_resources`;
- the ComfyUI ReActor 0.7 added a core without insightface, HyperSwap, ReSwapper, face boost, masking and swap weight;
- VisoMaster-Fusion (GPL-3) has the richest masking and restorer set.

Decision: a new extension with its own name (Visage), its own code (ONNX only), and features chosen
from both projects. Forge PR #1561 (open) removes `--onnxruntime-gpu`, because stable `onnxruntime-gpu`
now supports cu130. So Visage installs onnxruntime itself, but only when none is present.

**Done**
- Core `lib_visage`: detection (SCRFD/RetinaFace 10G, SCRFD 2.5G, YOLOv8-face, rotated faces, padding retry for tight crops),
  ArcFace, FairFace gender/age, swappers (HyperSwap 1a/1b/1c, inswapper, ReSwapper), pixel boost 1/2/4x,
  identity strength, masks (box, HyperSwap mask, XSeg, BiSeNet regions, keep mouth), LAB colour match, restorers
  (GFPGAN, CodeFormer, GPEN 256–2048, RestoreFormer++), face boost, face models (safetensors, blend, ReActor import).
- Forge: txt2img/img2img accordion (Source, Target, Swap, Mask, Restore, Refine, Face models, Models tabs),
  swap of the img2img input, refine pass (nested inpaint), Extras tab (swap / restore only), REST API, settings.
- install.py with the onnxruntime policy (see AGENTS.md invariant 1).
- 12 tests passing on Forge Neo's Python 3.13.12 / numpy 2.3.5 / onnxruntime 1.26 (CPU),
  including real swaps with an identity-similarity check.

- Loaded in a real Forge Neo 2.27 instance (local, port 7861, `--api`) with no errors. The txt2img and
  img2img accordions, the Extras accordion and Settings → Visage all render.
- API checked end to end: detect + FairFace gender/age, face model build, swap (face model and image, gender
  filter "female" → 3 of 3), restore (CodeFormer), list face models.
- `/sdapi/v1/txt2img` with `alwayson_scripts.Visage` (Anima realistic turbo, 768x1024): swap only, then swap + refine.
  Both complete and write `Visage` / `Visage refine` to the infotext. The refine pass changes the face area.

**Not verified yet**
- GPU execution providers other than CUDA (checked on 2026-10-18, see 0.4.0). The dev machine is AMD with plain
  `onnxruntime`; `onnxruntime-directml` should accelerate it on Windows.
- Swap of the img2img input, batch size > 1, and the Extras-tab path through the UI. The code paths exist but no click-test was done.

**Backlog**
- Optional SFW gate (FaceFusion NSFW models) if hosting on GitHub requires it.
- More swappers: SimSwap 512 / Ghost (need crossface embedding converters), AlphaFace.
- Face similarity readout in the UI; per-face preview of detected indexes.
- Video (Forge Neo video models / frame-by-frame).
