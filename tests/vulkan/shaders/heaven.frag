#version 450
layout(location = 0) in vec2 te_uv;
layout(location = 1) in vec3 te_normal;
layout(location = 2) in vec3 te_world_pos;

layout(set = 0, binding = 0) uniform sampler2D u_albedo_rgba8;
layout(set = 0, binding = 1) uniform sampler2D u_detail_bc7;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_normal_rough;

void main() {
    vec4 albedo = texture(u_albedo_rgba8, te_uv);
    vec4 detail = texture(u_detail_bc7, te_uv * 2.0);
    vec3 n = normalize(te_normal);
    vec3 light_dir = normalize(vec3(0.4, 0.7, 0.6));
    float ndotl = max(dot(n, light_dir), 0.15);

    vec3 lit = (albedo.rgb * 0.7 + detail.rgb * 0.3) * ndotl;
    out_color        = vec4(lit, 0.85);
    out_normal_rough = vec4(n * 0.5 + 0.5, clamp(length(te_world_pos) * 0.25, 0.0, 1.0));
}
