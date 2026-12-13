#version 450
layout(triangles, equal_spacing, ccw) in;

layout(location = 0) in vec3 tc_pos[];
layout(location = 1) in vec2 tc_uv[];
layout(location = 2) in vec3 tc_normal[];

layout(location = 0) out vec2 te_uv;
layout(location = 1) out vec3 te_normal;
layout(location = 2) out vec3 te_world_pos;

layout(push_constant) uniform TessParams {
    float outer_level;
    float inner_level;
    float disp_scale;
    float time_sec;
} pc;

void main() {
    vec3 p = gl_TessCoord.x * tc_pos[0] +
             gl_TessCoord.y * tc_pos[1] +
             gl_TessCoord.z * tc_pos[2];
    vec2 uv = gl_TessCoord.x * tc_uv[0] +
              gl_TessCoord.y * tc_uv[1] +
              gl_TessCoord.z * tc_uv[2];
    vec3 n = normalize(gl_TessCoord.x * tc_normal[0] +
                       gl_TessCoord.y * tc_normal[1] +
                       gl_TessCoord.z * tc_normal[2]);

    float ripple = sin(uv.x * 12.56637 + pc.time_sec) * cos(uv.y * 12.56637) * pc.disp_scale;
    p += n * ripple;

    te_uv        = uv;
    te_normal    = n;
    te_world_pos = p;
    gl_Position  = vec4(p, 1.0);
}
