# 48 · Browser spike: manim in Pyodide, drawn by the wgpu renderer

Spike, 2026-11-27/28. Local only, except the deployed demo. It answers whether
manim can run in a browser with the native renderer, and what it took. Its
findings about the scene ↔ renderer interface are in the second half.

## Result

<https://behackl.dev/manim/web/>: a playground page.

- An editor (CodeMirror) and Run: the scene runs in Pyodide, every frame becomes
  a render packet, and W's renderer (WebAssembly + WebGPU) draws the packets on a
  canvas, with play, scrub and loop.
- An **interactive** toggle: the scene keeps running, and the canvas's mouse,
  wheel and key events go to the scene's own handlers (`on_mouse_drag`,
  `on_key_press`, ...). Orbit, zoom and pan are manim's default camera controls.
- `Text` via manim-text (Rust: Parley + skrifa) with a bundled Inter (OFL).
  `MathTex`/`Tex` via MathJax, with parts, `set_color_by_tex` and
  `TransformMatchingTex` working.
- Examples: shapes, a graph with an updater, a lit 3D surface, 400 dots, text,
  equations (quadratic formula with `TransformMatchingTex`), and three
  interactive ones.

Only tested in Chrome (desktop, macOS, Apple GPU; headless Chromium). Safari,
Firefox and phones are untested.

## Where things are

| what | where |
|---|---|
| branch | `spike/wire-format` (on `refactor/wgpu-on-g` `85071ce71`), worktree `/tmp/lwork/wire`; commits `84f8a9298` … `4de1103d7` |
| byte format | `native/src/wire/` (`README.md`, `mod.rs` decoder, `driver.rs`), `manim/renderer/wgpu/wire.py` (writer) |
| browser module | `native/src/web.rs` (`Player`), feature `web` |
| page | `web/editor/index.html`; `web/py/` (`manim_web.py`, `browser_shims.py`, `quaternion.py`); `web/build.sh` |
| text | `~/code/manim-text` (`7a73500`, `713b673`); Pyodide wheel in `dist-pyodide/` |
| deployed | `www-data@benjamin:~/behackl.dev/manim/web/` (`index.html`, `manim-src.zip`, `pkg/`, the manim-text wheel, `fonts/`) |
| scratch | `/tmp/lwork/{webdemo,webshot,pyo,mj,mtext,wirebench,wgweb}` (not kept) |

Rebuild: `web/build.sh` (needs `wasm-bindgen-cli 0.2.129`, the
`wasm32-unknown-unknown` target, the manim-text Pyodide wheel and Inter), then copy
`web/editor/` to the server.

## How it fits together

```text
browser tab
├── Pyodide: manim (W's Python) + manim_web.PacketRenderer
│     scene → snapshots → Converter(wire) → PacketWriter → bytes ─┐
├── JS: collects packets / input events; MathJax (tex2svg)         │
└── WebAssembly: Player (wire decoder → resolver → W pipeline)  ◀──┘
      → WebGPU → <canvas>
```

- **Byte format (`native/src/wire/README.md`).** One packet per frame. Each
  value and node is sent once under an id that is never reused; later frames
  name it by id, and a dropped Python object is released in the next packet.
  The receiver keeps the objects it made, so an unchanged subtree is the same
  `Arc` and the resolver skips it as before. Ops are little-endian, 8-byte
  aligned and length-prefixed (unknown ops are skipped).
- **Same pixels:** packets and PyO3 objects gave identical frames in
  every scene compared (2D, lit 3D, 50k-point cloud).
- **Native crate changes:**
  - PyO3 is an optional feature (`python`, default);
  - `Gpu::prepare` makes the device asynchronously;
  - frames can be finished into a canvas texture (`RenderPipeline::render_into`,
    `Output::present`) without a readback;
  - shared GPUs are kept per thread on wasm.

  The desktop build and W's 58 renderer tests are unchanged.
- **Pyodide:**
  - pure-Python deps from PyPI (cloup needs click ≥ 8.5: `reinstall=True`);
  - a numpy `quaternion` stand-in (matches numpy-quaternion to 2e-15);
  - placeholder modules for av, cairo, manimpango, pathops, mapbox_earcut,
    moderngl, watchdog and screeninfo, which raise "not available in the
    browser" when used.
- **Text:** manim-text's `Text` replaces `manim.Text` (`install_text`).
  Glyphs know their source characters, so `t2c` and slicing work with ligatures.
- **Math:** `install_math` replaces `tex_to_svg_file`:
  - MathTex's dvisvgm group specials become `\cssId{...}{{}...}` (the `{}`
    keeps an id MathJax drops when a `\cssId` holds only another);
  - MathJax's SVG is rescaled to dvisvgm's points (within ~1% of LaTeX for
    most expressions, 7% for a sum with limits).

## Numbers

| | |
|---|---|
| renderer `.wasm` | 1.15 MB (380 KB gzipped) |
| manim source zip | 0.76 MB |
| manim-text wheel | 0.79 MB; Inter ×2: 1.8 MB |
| CDN, per visitor | Pyodide + numpy + scipy + …; MathJax 2.3 MB; CodeMirror |
| first frames, cold | ~10 s local server; ~26 s live with MathJax |
| `import manim` (Pyodide) | 1.3 s |
| draw call | ~4 ms/frame at 960×540 |
| Python per frame (interactive) | 1.5–4 ms for the examples |
| packets after frame 1 | 1–30 KB typical; 35 MB/4 s for 400 dots re-sending points |

## Rough edges of the current interface

These are what the spike needed beyond the public API. Each item says where it
belongs.

### Scene / Manager (PR D–E territory: `Manager`, run loop, output)

1. **Getting every frame without writing a file.**
   - The spike adds a `_RunListener` that calls `frame.drawn()` (through the
     private `Manager._add_listener`) and renders with `dry_run=True`.
   - An output mode "frames to a callback/sink" (like `format="none"`, but
     drawing every frame) would make both hooks unnecessary.
   - `Manager.evaluate(frame_times=..., on_frame=...)` is close, but it draws
     only requested frames, through the image renderer.
2. **Any video output sets up av,** even when nothing is encoded:
   `resolve_video_encoder` validates the codec with av for every video format.
   Only `none`/still formats avoid it. Import av lazily and validate when
   encoding starts.
3. **Live frames outside a play.** Interactive mode calls `scene.update_mobjects`,
   `scene.update_self` and `Manager._frame()` (private), then hands the result
   to the renderer. A public "advance by dt and draw one frame" (what the
   OpenGL interactive loop does internally) would cover it.
4. **Preview input is OpenGL-window shaped.**
   - `Scene.on_mouse_*`/`on_key_*` take pyglet key codes and button bitmasks;
     the spike translates browser events into them.
   - `Scene._preview()` has to be overridden to report held keys (shift-pan).
   - A small renderer-neutral `PreviewInput` (points in scene units, key
     names) would serve windows and canvases.
   - Wheel offsets are pyglet-sized: browser wheel deltas needed scaling, or
     one notch zoomed 10×.
5. **The renderer setting accepts names only:** `config.renderer` rejects
   factory objects. A factory goes to `Scene(renderer=...)`. That's
   fine, but worth a line in the renderer guide.

### Renderer protocol (PR E: `renderer/protocol.py`, writing a renderer)

6. **A renderer that never has pixels.** The packet renderer returns a frame
   whose `pixels()` is a dummy, since pixels live on the canvas. The protocol
   assumes every frame can be read back; a frame that is only presented should
   be allowed to say so.
7. **`Frame.pixels()` everywhere.** `get_image`, PNG output and tests all
   read pixels; nothing breaks in the browser because none of them run there.
   Worth keeping in mind for a "present only" capability.

### Native side (W)

8. **Wrong exception name.** `python/renderer.rs` raises
   `manim.renderer.protocol.CapabilityException`, which does not exist (it is
   `CapabilityError`), so an unsupported scene gives `AttributeError`. Fixed
   on the spike branch only. W needs it.
9. **Packets as the native interface.** The spike keeps PyO3 objects and
   packets side by side (`transport=`). Packets need no Python objects in
   Rust. The same decoder serves a desktop module, a browser module or another
   process, and the 2 tests that inspect PyO3 objects are the only users of
   them. Worth deciding before W goes upstream.
10. **Unbounded frame sizes** crashed wgpu (found by fuzzing packets); the
    decoder now limits sides to 8192. The PyO3 path should check too.
11. **Canvas format:** Chrome prefers `bgra8unorm` on macOS; the player
    configures `rgba8unorm` (one extra copy). A one-line change.
12. **Blocking waits:** `pollster::block_on` in device creation and shader error
    scopes, and `poll(Wait)` in readback. On wasm they're bypassed
    (`Gpu::prepare`, no error scope: shader errors go to the console).

### Dependencies (import-time, all PRs)

13. **Modules imported at `import manim` that only some paths need:**
    - av (`video_encoder`, `scene_file_writer`, `audio_mixer`, `commands`);
    - cairo (`renderer/cairo`, `utils/testing`);
    - manimpango (`text_mobject`);
    - pathops (`boolean_ops`);
    - mapbox_earcut (`space_ops`; `earclip_triangulation` has no callers left);
    - srt (`_run/listeners`, `scene_file_writer`);
    - watchdog (`scene`);
    - numpy-quaternion (`utils/transform`, `wgpu/convert`).

    Lazy imports and a numpy quaternion would remove every shim except the
    renderer-specific ones.
14. **scipy** is downloaded for two sparse-matrix uses (`_mesh.py`,
    `_placement.py`); it is the largest Pyodide download.

### Text and math

15. **`Text` through Pango** has no browser path. manim-text works (Parley +
    skrifa, same `Text` keywords; layout sizes are hand-calibrated to Pango's).
    Text has to be its own wheel or a helpers wheel, not part of `_native`:
    in the browser the renderer is a separate module Pyodide cannot import.
16. **`MathTex` is tied to dvisvgm.** Parts are found through
    `\special{dvisvgm:raw <g id=...>}` in the TeX source. MathJax could
    reproduce that (as `\cssId`), but a backend-neutral "mark this part" hook
    in `tex_mobject` would let LaTeX, MathJax or Typst plug in cleanly.
    Custom `TexTemplate` preambles have no MathJax equivalent.

## Timeline prototype

The playground displays the existing `manim.timeline` capture from the packet
render. Drag in the ruler or on the play/wait blocks; the range input also works
with the keyboard. Section markers are gold. The timeline is for recorded
playback, not interactive mode.

A small index maps each logical frame span to one packet, so frozen waits keep
their full duration without duplicating render data. Skipped plays are shown in
gray; playback holds the preceding image, or shows the first image if the skip
precedes any output. Every 60 emitted packets a new writer makes an independent
chunk. The WASM player resets just its decoder, applies intervening packets
without drawing, and presents the requested frame. It keeps its device and
canvas alive between seeks. The page also accepts the old WASM player: in that
case it writes one continuous stream and uses prefix replay for rewinds.

Run `web/build.sh` to build the full version, or update the HTML, add
`timeline.mjs`, and update `manim_web.py` in an existing `manim-src.zip` to try
the older-player fallback. Text assets are unchanged. Tests:

```sh
node --test web/tests/timeline.test.mjs
PYTHONPATH=web/py python -m pytest web/tests
```

## Not done (candidates, none needed for a decision)

- Streaming frames while Python renders; input during `self.play(...)` (JSPI or a
  Web Worker with COOP/COEP headers).
- Picking (mobject under the cursor); touch input.
- Packet compression, or not re-sending unchanged point arrays of updater-driven
  mobjects.
- WebCodecs video export from the canvas.
- Boolean operations (linesweeper evaluated, shelved: 32 ms vs Skia 6 ms for 200
  circles, a sliver on `A − A`), Typst, `MarkupText`/`Paragraph`/`Code`.
- Self-hosting Pyodide/MathJax/CodeMirror instead of CDNs; trimming fonts.
