#version 330

// What a point looks like (RPointLook): an antialiased disc, a square of whole
// pixels, a shaded sphere or a soft gaussian splat; with an outline ring and a
// glow. Colors are straight alpha; the cloud's opacity multiplies them.

in vec4 v_color;
in vec2 v_uv;
in float v_pixels;
in float v_frame_z;

uniform float shape;             // 0 disc, 1 square, 2 sphere, 3 gaussian
uniform float opacity;
uniform float outline_width;     // fraction of the diameter
uniform vec4 outline_color;
uniform float glow;              // halo reach, fraction of the diameter
uniform float additive;          // 1: premultiplied output for additive blending

out vec4 frag_color;

#include ../include/frame_depth.glsl

void main(){
    float r = length(v_uv);                  // 1 at the point's edge
    float aa = 2.0 / max(v_pixels, 1e-3);    // one pixel, in uv
    vec4 color = v_color;
    float coverage;
    if (shape > 0.5 && shape < 1.5){
        coverage = 1.0;                      // square: the quad is the point
    } else if (shape > 2.5){
        coverage = exp(-2.0 * r * r);        // gaussian: 1 at the centre, 0.14 at r = 1
    } else {
        coverage = clamp((1.0 - r) / aa + 0.5, 0.0, 1.0);
        if (shape > 1.5 && r < 1.0){
            // A sphere lit from the upper left, front facing.
            vec3 n = vec3(v_uv, sqrt(max(0.0, 1.0 - r * r)));
            vec3 l = normalize(vec3(-0.5, 0.6, 0.8));
            float diffuse = max(dot(n, l), 0.0);
            float spec = pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
            color.rgb = color.rgb * (0.25 + 0.75 * diffuse) + vec3(0.35 * spec);
        }
        if (outline_width > 0.0){
            // A ring of outline_width diameters inside the edge.
            float inner = 1.0 - 2.0 * outline_width;
            float ring = clamp((r - inner) / aa + 0.5, 0.0, 1.0);
            color = mix(color, outline_color, ring);
        }
    }
    float alpha = color.a * coverage;
    if (glow > 0.0 && shape < 0.5 || glow > 0.0 && shape > 1.5 && shape < 2.5){
        // A halo outside the disc: fades over `glow` diameters.
        float halo = exp(-3.0 * pow(max(r - 1.0, 0.0) / (2.0 * glow), 2.0));
        float outside = 1.0 - coverage;
        color.rgb = mix(color.rgb, v_color.rgb, outside);
        alpha = alpha + v_color.a * 0.55 * halo * outside;
    }
    alpha *= opacity;
    if (alpha <= 0.002) discard;
    // The depth of the point's centre, as meshes write theirs: spheres hide
    // what is behind them, meshes included.
    gl_FragDepth = frame_depth(v_frame_z);
    frag_color = additive > 0.5 ? vec4(color.rgb * alpha, alpha) : vec4(color.rgb, alpha);
}
