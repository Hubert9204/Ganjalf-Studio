shader_type spatial;
// Grass blades around the eye. Every blade finds its own place, height and ground from the world's
// maps, so nothing is computed by the game: the field simply follows the player.
render_mode cull_disabled, diffuse_burley, shadows_disabled;
global uniform vec3 eye;
global uniform float wind;
global uniform vec4 walker;
uniform sampler2D height_map : filter_linear, repeat_disable;
uniform sampler2D ground_map : filter_nearest, repeat_disable;
uniform sampler2D tone_map : filter_linear, repeat_disable;
uniform float half_size = 1024.0;
uniform float field = 70.0;
uniform float blade = 0.62;
uniform vec3 low_colour : source_color = vec3(0.23, 0.35, 0.13);
uniform vec3 top_colour : source_color = vec3(0.60, 0.74, 0.32);
varying float up;
varying vec3 tone;

vec2 scatter(float n) { return fract(sin(vec2(n * 12.9898, n * 78.233)) * vec2(43758.5453, 24634.6345)); }

void vertex() {
	float id = float(INSTANCE_ID);
	vec2 spot = scatter(id + 1.0) * field;
	vec2 at = spot + floor((eye.xz - spot) / field + 0.5) * field;
	vec2 uv = (at + half_size) / (half_size * 2.0);
	vec2 r = scatter(id + 7.7);
	float d = distance(at, eye.xz);
	float ground = texture(ground_map, uv).r;
	float keep = step(ground * 255.0, 0.5) * (1.0 - smoothstep(field * 0.30, field * 0.49, d + r.x * 5.0));
	float clump = 0.55 + 0.75 * texture(tone_map, uv * 37.0).g;
	float size = blade * (0.55 + r.y * 0.75) * clump * keep;
	up = VERTEX.y;
	float a = r.x * 6.28318;
	vec3 side = vec3(cos(a), 0.0, sin(a));
	float roll = sin(TIME * 1.4 + at.x * 0.22 + at.y * 0.13) * 0.5 + sin(TIME * 3.1 + at.x * 0.6) * 0.18;
	vec3 lean = vec3(-side.z, 0.0, side.x) * (0.22 + r.y * 0.3) + vec3(0.7, 0.0, 0.42) * (0.25 + roll) * wind * 0.5;
	vec3 away = vec3(at.x - walker.x, 0.0, at.y - walker.z);
	lean += normalize(away + 0.001) * (1.0 - smoothstep(0.2, 1.1, length(away))) * walker.w;
	vec3 p = side * VERTEX.x * (0.7 + 0.6 * r.x) * step(0.01, keep);
	p += vec3(0.0, up * size, 0.0) + lean * up * up * size;
	VERTEX = p + vec3(at.x, texture(height_map, uv).r - 0.04, at.y);
	NORMAL = normalize(vec3(0.0, 1.0, 0.0) + side * VERTEX.x * 0.0 + lean * 0.35);
	tone = texture(tone_map, uv).rgb * (0.88 + 0.24 * r.y);
}

void fragment() {
	ALBEDO = mix(low_colour, top_colour, up * up * 0.8 + 0.1) * tone;
	ROUGHNESS = 0.85;
	SPECULAR = 0.12;
	AO = 0.45 + 0.55 * up;
	BACKLIGHT = top_colour * 0.32 * up;
	if (!FRONT_FACING) NORMAL = -NORMAL;
}
