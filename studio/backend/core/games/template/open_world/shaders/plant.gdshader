shader_type spatial;
// Trees, bushes and flowers drawn by the thousand. Each instance is shown between from_m and to_m
// from the player's eye and shrinks away at the edge, so near and far versions hand over quietly.
render_mode cull_disabled, diffuse_burley;
global uniform vec3 eye;
global uniform float wind;
uniform sampler2D picture : source_color, filter_linear_mipmap_anisotropic, hint_default_white;
uniform sampler2D relief : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D wear : hint_default_white, filter_linear_mipmap_anisotropic;  // shade, roughness, metal
uniform bool real = false;  // the model has those two
uniform bool leaves = false;
uniform vec4 plain : source_color = vec4(0.0);  // the colour of a model that has none on its vertices
uniform float sway = 0.0;
uniform float tall = 6.0;
uniform float from_m = 0.0;
uniform float to_m = 100000.0;
uniform vec3 tint : source_color = vec3(1.0);
varying float show;

void vertex() {
	vec3 root = MODEL_MATRIX[3].xyz;
	float d = distance(root.xz, eye.xz);
	show = smoothstep(from_m - 6.0, from_m, d + (from_m <= 0.0 ? 7.0 : 0.0)) * (1.0 - smoothstep(to_m * 0.94, to_m, d));
	float h = clamp(VERTEX.y / tall, 0.0, 1.5);
	float phase = dot(root.xz, vec2(0.13, 0.17));
	float gust = sin(TIME * 0.9 + phase) * 0.6 + sin(TIME * 2.3 + phase * 3.1) * 0.25;
	vec3 push = vec3(gust, 0.0, gust * 0.6) * h * h * sway * wind * 0.045 * tall;
	if (leaves) push += sin(TIME * 4.0 + VERTEX.zxy * 5.0 + phase) * 0.028 * sway * wind;
	VERTEX = (VERTEX + push) * step(0.004, show) * mix(0.5, 1.0, show);
	if (plain.a > 0.0) COLOR.rgb = plain.rgb;
	COLOR.rgb *= tint * (0.86 + 0.28 * fract(phase * 7.3));
}

void fragment() {
	vec4 t = texture(picture, UV);
	ALBEDO = COLOR.rgb * t.rgb;
	ROUGHNESS = 0.92;
	SPECULAR = leaves ? 0.12 : 0.25;
	if (real) {
		vec3 worn = texture(wear, UV).rgb;
		NORMAL_MAP = texture(relief, UV).rgb;
		AO = worn.r;
		ROUGHNESS = worn.g;
	}
	if (leaves) {
		ALPHA = t.a;
		ALPHA_SCISSOR_THRESHOLD = 0.42;
		if (!FRONT_FACING) NORMAL = -NORMAL;
		BACKLIGHT = COLOR.rgb * vec3(0.55, 0.62, 0.22);
	}
}
