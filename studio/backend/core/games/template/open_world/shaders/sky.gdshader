shader_type sky;
// Day, dusk and night from the sun's height; clouds, stars and a moon.
uniform float cover : hint_range(0, 1) = 0.42;
uniform float storm : hint_range(0, 1) = 0.0;
uniform vec3 day_top : source_color = vec3(0.16, 0.40, 0.78);
uniform vec3 day_low : source_color = vec3(0.62, 0.80, 0.93);
uniform vec3 dusk : source_color = vec3(0.98, 0.50, 0.25);
uniform vec3 night_top : source_color = vec3(0.010, 0.016, 0.045);
uniform vec3 night_low : source_color = vec3(0.035, 0.055, 0.12);
uniform vec3 sun_way = vec3(0.0, 1.0, 0.0);

float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
	float v = 0.0, a = 0.5;
	for (int i = 0; i < 5; i++) { v += noise(p) * a; p = p * 2.03 + 17.0; a *= 0.5; }
	return v;
}

void sky() {
	vec3 way = EYEDIR;
	float up = max(way.y, 0.0);
	float light = smoothstep(-0.14, 0.16, sun_way.y);
	float low_sun = exp(-pow((sun_way.y - 0.02) * 6.5, 2.0));
	vec3 clear = mix(day_low, day_top, pow(up, 0.55));
	vec3 dark = mix(night_low, night_top, pow(up, 0.5));
	vec3 c = mix(dark, clear, light);
	float toward = max(dot(way, sun_way), 0.0);
	c = mix(c, dusk, low_sun * (1.0 - pow(up, 0.42)) * (0.30 + 0.70 * pow(toward, 3.0)));
	c += vec3(1.0, 0.78, 0.5) * pow(toward, 220.0) * 0.5 * light;
	if (!AT_CUBEMAP_PASS) {
		c += vec3(1.0, 0.9, 0.7) * smoothstep(0.99935, 0.99965, toward) * 14.0 * light;
		vec3 moon = normalize(-sun_way + vec3(0.25, 0.1, 0.3));
		float m = dot(way, moon);
		c += vec3(0.85, 0.9, 1.0) * smoothstep(0.99955, 0.9997, m) * 1.6 * (1.0 - light);
		c += vec3(0.3, 0.4, 0.6) * pow(max(m, 0.0), 90.0) * 0.16 * (1.0 - light);
		vec2 g = way.xz / (abs(way.y) + 0.35) * 110.0;
		float star = hash(floor(g));
		float dot_ = smoothstep(0.42, 0.0, length(fract(g) - 0.5));
		c += vec3(0.9, 0.95, 1.0) * step(0.985, star) * dot_ * (1.0 - light) * up * (0.7 + 0.5 * sin(TIME * 2.0 + star * 900.0));
	}
	if (way.y > 0.01) {
		vec2 p = way.xz / (way.y + 0.12) * 1.15 + vec2(TIME * 0.006, TIME * 0.002);
		float d = fbm(p);
		float amount = clamp(cover + storm * 0.5, 0.0, 1.0);
		float cloud = smoothstep(0.78 - amount * 0.55, 0.98 - amount * 0.42, d);
		float thick = smoothstep(0.4, 0.9, fbm(p + sun_way.xz * 0.16));
		vec3 lit = mix(vec3(0.05, 0.065, 0.11), mix(vec3(1.0, 0.99, 0.97), vec3(0.62, 0.68, 0.76), thick * 0.75), light);
		lit = mix(lit, dusk * 1.05, low_sun * 0.55);
		lit = mix(lit, vec3(0.27, 0.30, 0.35) * mix(0.15, 1.0, light), storm * 0.8);
		c = mix(c, lit, cloud * smoothstep(0.01, 0.2, way.y) * 0.93);
	}
	COLOR = c;
}
