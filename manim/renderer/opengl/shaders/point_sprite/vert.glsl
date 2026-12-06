#version 330

// Point clouds (RPointCloud): one instanced quad per point. Per point (instance
// attributes): position, color, size; per cloud (uniforms): placement, opacity
// and look. The quad faces the camera and is `size` across, in scene units or in
// pixels, kept within min_pixels and max_pixels.

#include ../include/camera_uniform_declarations.glsl

in vec2 corner;          // the quad's corner, -1 or 1 each way
in vec3 point;           // per instance
in vec4 color;           // per instance
in float size;           // per instance

uniform mat3 model_linear;
uniform vec3 model_offset;
uniform vec2 pixel_shape;        // the target's size in pixels
uniform float pixels_per_unit;   // scene units to pixels at the frame (no perspective)
uniform float model_scale;       // scene sizes are the cloud's: scaled with it
uniform float size_in_pixels;    // 1: size is in pixels at the reference frame size
uniform float pixel_scale;       // target size over reference size
uniform float min_pixels;
uniform float max_pixels;
uniform float pad;               // how far the quad reaches past the point, in diameters
uniform float snap;              // 1: whole pixels, snapped to the pixel grid (squares)

out vec4 v_color;
out vec2 v_uv;                   // -1..1 across the point's diameter (more with pad)
out float v_pixels;              // the drawn diameter in pixels
out float v_frame_z;             // the point's z in the camera's frame, for its depth

#include ../include/position_point_into_frame.glsl
#include ../include/get_gl_Position.glsl

void main(){
    vec3 placed = model_linear * point + model_offset;
    vec3 framed = position_point_into_frame(placed);
    vec4 center = get_gl_Position(framed);
    float scale = 1.0;
    if (focal_distance > 0.0 && size_in_pixels < 0.5){
        scale = perspective_scale_factor(framed.z, focal_distance);
    }
    float pixels = size_in_pixels > 0.5
        ? 1.0 + (size - 1.0) * pixel_scale
        : size * model_scale * pixels_per_unit * scale;
    pixels = clamp(pixels, min_pixels, max_pixels);
    vec2 ndc = center.xy / center.w;
    if (snap > 0.5){
        pixels = max(1.0, floor(pixels));
        vec2 pixel = (ndc * 0.5 + 0.5) * pixel_shape;
        pixel = floor(pixel - 0.5 * pixels + 0.5) + 0.5 * pixels;
        ndc = pixel / pixel_shape * 2.0 - 1.0;
    }
    float reach = 0.5 * pixels * (1.0 + pad) + (snap > 0.5 ? 0.0 : 1.0);
    vec2 offset = corner * reach / pixel_shape * 2.0;
    gl_Position = vec4((ndc + offset) * center.w, center.z, center.w);
    v_color = color;
    v_uv = corner * reach / (0.5 * pixels);
    v_pixels = pixels;
    v_frame_z = framed.z;
}
