#version 330

#include ../include/camera_uniform_declarations.glsl

in vec3 point;
in vec3 normal;
in vec4 color;
in vec2 uv;
in vec4 edge;
in vec4 stroke;

// Where the mesh is (RNode.transform): placed = model_linear * point + model_offset.
// Normals turn with model_normal, the cofactor matrix of model_linear.
uniform mat3 model_linear;
uniform vec3 model_offset;
uniform mat3 model_normal;

out vec3 v_scene_point;
out vec3 v_scene_normal;
out vec4 v_color;
out vec2 v_uv;
out vec4 v_edge;
out vec4 v_stroke;
// The point's z in the camera's frame: its depth (frame_depth) per fragment.
out float v_frame_z;

#include ../include/position_point_into_frame.glsl
#include ../include/get_gl_Position.glsl

void main(){
    vec3 placed = model_linear * point + model_offset;
    v_scene_point = placed;
    // Unit length per vertex, as normals computed from placed points are; a
    // normal without direction points up, as there.
    vec3 n = model_normal * normal;
    float n_length = length(n);
    v_scene_normal = n_length > 0.0 ? n / n_length : vec3(0.0, 0.0, 1.0);
    v_color = color;
    v_uv = uv;
    v_edge = edge;
    v_stroke = stroke;
    vec3 frame_point = position_point_into_frame(placed);
    v_frame_z = frame_point.z;
    gl_Position = get_gl_Position(frame_point);
}
