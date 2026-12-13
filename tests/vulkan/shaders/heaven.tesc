#version 450
layout(vertices = 3) out;

layout(location = 0) in vec3 v_pos[];
layout(location = 1) in vec2 v_uv[];
layout(location = 2) in vec3 v_normal[];

layout(location = 0) out vec3 tc_pos[];
layout(location = 1) out vec2 tc_uv[];
layout(location = 2) out vec3 tc_normal[];

layout(push_constant) uniform TessParams {
    float outer_level;
    float inner_level;
    float disp_scale;
    float time_sec;
} pc;

void main() {
    tc_pos[gl_InvocationID]    = v_pos[gl_InvocationID];
    tc_uv[gl_InvocationID]     = v_uv[gl_InvocationID];
    tc_normal[gl_InvocationID] = v_normal[gl_InvocationID];

    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = pc.outer_level;
        gl_TessLevelOuter[1] = pc.outer_level;
        gl_TessLevelOuter[2] = pc.outer_level;
        gl_TessLevelInner[0] = pc.inner_level;
    }
}
