# wire: render objects as bytes

The renderer's input as one byte packet per frame, so the scene side
needs no objects of the renderer's language: Python writes the packet
(`manim/renderer/wgpu/wire.py`) and hands over the bytes; in a browser,
Pyodide hands them through JavaScript to the WebAssembly renderer the
same way.

## The idea

The scene side already keeps the render objects of what did not change
(`Converter`), and the renderer relies on it: a subtree that is the same
object as last frame is skipped (`Arc::ptr_eq` in resolve/). The wire
keeps that meaning across the boundary:

- Every value (points, fill, stroke, mesh, material, texture, point
  cloud) and every node is **sent once**, under an id that is never
  reused. Later frames name it by id; the receiver keeps the object it
  made from it, so an unchanged subtree is the very same `Arc`.
- When the scene side's object is gone (Python's garbage collector), the
  next packet **releases** its id, and the receiver drops it.
- A frame is the ops that define what is new, then `FRAME`: the root
  (and overlay) node ids and the frame's settings.

A still scene sends a few hundred bytes per frame (the new root group and
the settings); a moving mobject sends its new points and node; nothing is
sent twice.

## Layout

Little-endian; every op starts at a multiple of 8 bytes.

```text
packet  := "MNMW" u16 version u16 0   op*
op      := u16 tag  u16 0  u32 length  body[length]   (length % 8 == 0)
```

An op's length lets a reader skip tags it does not know. Arrays are raw
rows (f64, f32, u32, u8), each padded to 8 bytes. Ids are u64; 0 is "none".

| tag | op | body |
|---|---|---|
| 1 | `POINTS` | id, dimension u32, count u32, f64 rows |
| 2 | `FILL` | id, image id, colors u32, opacities u32, f64 colors, f64 opacities |
| 3 | `STROKE` | id, cap, counts (colors, opacities, widths, joints), arrays |
| 4 | `MESH` | id, vertices, indices, flags (uvs, tangents), f32 rows, u32 indices |
| 5 | `MATERIAL` | id, factors (f64), 5 texture ids, shader id |
| 6 | `TEXTURE` | id, width, height, RGBA8 rows |
| 7 | `CLOUD` | id, counts, f32 positions, colors, sizes |
| 16 | `NODE` | id, uid, kind, alpha, transform, the kind's fields (child and value ids) |
| 32 | `RELEASE` | count, ids |
| 48 | `FRAME` | root id, overlay id, pipeline and view settings, cameras, effects |

A `FRAME`'s effects are a count (u32, u32 0) and the image effects in
chain order, each a u32 kind:

```text
bloom   := u32 0  u32 levels  f32 threshold, knee, intensity, radius
shader  := u32 1  u32 stage (0 lit, 1 frame)  u32 code length  u32 values
           u32 0  u32 0  code (UTF-8, padded)  f32 values (padded)
```

They are pipeline settings: a frame with other effects than the last
makes a new pipeline, which resolves the kept scenes again (nothing is
sent again).

A node's children and values are defined before the node (the writer
walks the tree children first), so a reader makes every object in one
pass, in order.

## Notes

- **Validation:** every count is checked against the op's length before
  it is read, and every id against what was defined: a bad packet is an
  `Error::Invalid`, never a panic.
- **Versions:** values made from the wire get new versions as usual; a
  value sent once keeps its version for as long as its id lives.
- **Not here:** particles, surface shaders, spot and directional lights
  (the converter makes none of them yet).
