shader_type spatial;
// The sea and the lakes: one sheet at height 0, coloured by depth, foam where it meets the land.
render_mode cull_disabled, specular_schlick_ggx;
uniform sampler2D screen : hint_screen_texture, repeat_disable, filter_linear_mipmap;
uniform sampler2D depth : hint_depth_texture, repeat_disable, filter_nearest;
uniform vec3 shallow : source_color = vec3(0.16, 0.52, 0.56);
uniform vec3 deep : source_color = vec3(0.02, 0.13, 0.22);
varying vec3 world;

vec2 hash2(vec2 p) { return fract(sin(vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash2(i).x, hash2(i + vec2(1, 0)).x, f.x), mix(hash2(i + vec2(0, 1)).x, hash2(i + vec2(1, 1)).x, f.x), f.y);
}
float waves(vec2 p) {
	return noise(p * 0.55 + TIME * vec2(0.35, 0.2)) * 0.5 + noise(p * 1.3 - TIME * vec2(0.3, 0.5)) * 0.3 + noise(p * 3.1 + TIME * vec2(0.6, -0.4)) * 0.14;
}

void vertex() { world = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }

void fragment() {
	float far = length(world - CAMERA_POSITION_WORLD);
	float calm = 1.0 / (1.0 + far * 0.02);
	float e = 0.12;
	float h = waves(world.xz);
	vec3 n = normalize(vec3((h - waves(world.xz + vec2(e, 0.0))) * 2.2 * calm, 1.0, (h - waves(world.xz + vec2(0.0, e))) * 2.2 * calm));
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz);
	vec4 back = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, texture(depth, SCREEN_UV).r, 1.0);
	float under = max(-back.z / back.w + VERTEX.z, 0.0);
	vec2 bent = SCREEN_UV + n.xz * 0.035 * clamp(under, 0.0, 1.0) * calm;
	float clear = exp(-under * 0.42);
	vec3 body = mix(deep, shallow, exp(-under * 0.16));
	vec3 seen = textureLod(screen, bent, 0.0).rgb;
	float foam = (1.0 - smoothstep(0.0, 0.75, under)) * smoothstep(0.35, 0.62, noise(world.xz * 2.4 + TIME * 0.35) + 0.25 * sin(under * 9.0 - TIME * 2.2));
	ALBEDO = mix(body * (1.0 - clear), vec3(0.93, 0.97, 1.0), foam * 0.85);
	EMISSION = seen * clear * vec3(0.75, 0.93, 0.95) * (1.0 - foam * 0.85);
	ROUGHNESS = mix(0.06, 0.55, foam) + 0.10 * (1.0 - calm);
	SPECULAR = 0.55;
	ALPHA = smoothstep(0.0, 0.09, under);
}
