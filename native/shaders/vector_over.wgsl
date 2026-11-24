// A layer of shapes over the resolved vector layer ("over" blending,
// premultiplied): the shapes drawn with MSAA after a run of points drawn
// without (passes/vector.rs). They are drawn into a cleared layer and put
// over the rest at once, which is the same as blending each over it, as
// "over" is associative.

#include "fullscreen.wgsl"

@group(0) @binding(0) var layer: texture_2d<f32>;

@fragment
fn fs_layer(in: FullscreenVertex) -> @location(0) vec4<f32> {
    return textureLoad(layer, vec2<i32>(floor(in.position.xy)), 0);
}
