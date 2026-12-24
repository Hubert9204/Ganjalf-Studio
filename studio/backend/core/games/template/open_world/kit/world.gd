class_name World
extends Node3D
## The open world: ground, sky, sea, plants, buildings, weather. Built from world/ (made by the
## toolkit from world.json) and shown around the player only, so size costs little.
##
## Useful from game code:  Game.world.ground(x, z)   Game.world.place("Name")   Game.world.hour = 21
##                         Game.world.weather = "storm"   Game.world.put("tent", x, z)

signal ready_to_play

const NEAR := 120.0  ## metres where plants are shown in full; beyond, their light version
const BLOCK := 4  ## far plants are drawn in squares of BLOCK x BLOCK cells
const TEXTURE_SCALE := {"grass": 0.16, "forest": 0.2, "dirt": 0.2, "rock": 0.07, "sand": 0.16, "snow": 0.12}
const LIGHTS := {
	"campfire": [Color(1.0, 0.55, 0.22), 9.0, 0.9, true],
	"lamp_post": [Color(1.0, 0.76, 0.42), 9.0, 2.1, false],
	"candle": [Color(1.0, 0.7, 0.35), 4.0, 1.0, true],
	"lantern": [Color(1.0, 0.72, 0.38), 7.0, 0.8, false],
	"torch": [Color(1.0, 0.55, 0.22), 8.0, 1.0, true],
	"altar": [Color(0.35, 0.8, 1.0), 8.0, 2.5, false],
	"house": [Color(1.0, 0.72, 0.4), 7.0, 2.0, false],
}

var hour := 9.0  ## time of day, 0..24
var day := 1
var day_minutes := 24.0  ## real minutes in a day; 0 stops time
var weather := "clear"  ## clear, cloudy, fog, rain, storm, snow
var layout: Dictionary = {}
var half := 512.0
var terrain: Terrain3D
var player: Player
var props: Dictionary = {}  ## id -> the node, for props that have an id

var _sun: DirectionalLight3D
var _env: Environment
var _sky: ShaderMaterial
var _plants: PackedByteArray
var _kinds: Array = []
var _cells: Dictionary = {}
var _blocks: Dictionary = {}
var _solid: Dictionary = {}
var _queue: Array = []
var _last := Vector2i(99999, 99999)
var _grass: MultiMeshInstance3D
var _rain: GPUParticles3D
var _snow: GPUParticles3D
var _models: Dictionary = {}
var _shapes: Dictionary = {}
var _night_lights: Array[OmniLight3D] = []
var _mix := {"cover": 0.3, "storm": 0.0, "fog": 0.0007, "wet": 0.0, "wind": 0.6}


func _ready() -> void:
	Game.world = self
	RenderingServer.global_shader_parameter_add(&"eye", RenderingServer.GLOBAL_VAR_TYPE_VEC3, Vector3.ZERO)
	RenderingServer.global_shader_parameter_add(&"wind", RenderingServer.GLOBAL_VAR_TYPE_FLOAT, 0.6)
	RenderingServer.global_shader_parameter_add(&"walker", RenderingServer.GLOBAL_VAR_TYPE_VEC4, Vector4(0, -99, 0, 0))
	var text := FileAccess.get_file_as_string("res://world/layout.json")
	layout = JSON.parse_string(text) if text else {}
	if layout.is_empty():
		push_error("world/ is missing: build the project first")
		return
	half = layout.half
	var land: Dictionary = Game.land.get("sky", {})
	hour = land.get("hour", 9.0)
	day_minutes = land.get("day_minutes", 24.0)
	weather = land.get("weather", "clear")
	_make_sky()
	_make_ground()
	_make_water()
	_make_grass()
	_make_falling()
	_kinds = layout.plant_kinds
	_plants = FileAccess.get_file_as_bytes("res://world/plants.bin")
	for prop: Dictionary in layout.props:
		_place_prop(prop)
	for one: Dictionary in layout.places:
		if one.has("inside"):
			_make_doors(one)
	_mix_weather(1.0)
	player = Player.new()
	add_child(player)
	player.global_position = Vector3(layout.spawn[0], layout.spawn[1], layout.spawn[2])
	if terrain:
		terrain.set_camera(player.camera)
	Game.begin()
	stream(true)
	ready_to_play.emit()


# ---------------------------------------------------------------- questions

## Height of the ground, in metres above the sea.
func ground(x: float, z: float) -> float:
	var h: float = terrain.data.get_height(Vector3(x, 0, z)) if terrain else 0.0
	return h if is_finite(h) else -60.0


## A point standing on the ground.
func on_ground(x: float, z: float, up := 0.0) -> Vector3:
	return Vector3(x, ground(x, z) + up, z)


## {name, kind, x, y, z, radius} of a place in world.json, or an empty dictionary.
func place(place_name: String) -> Dictionary:
	for one: Dictionary in layout.places:
		if one.name == place_name:
			return one
	return {}


## Whether a position is indoors: dungeons are kept far above the land, out of sight.
func inside(where: Vector3) -> bool:
	return where.y > 900.0


## The place a position is in, or an empty dictionary.
func place_at(where: Vector3) -> Dictionary:
	for one: Dictionary in layout.places:
		if inside(where):
			if one.has("inside") and absf(where.y - float(one.inside.y)) < 25.0:
				return one
			continue
		if Vector2(where.x - one.x, where.z - one.z).length() < one.radius:
			return one
	return {}


func is_night() -> bool:
	return hour < 6.0 or hour > 19.5


## A dry, walkable point near ``middle``, at most ``radius`` metres away.
func free_spot(middle: Vector3, radius: float, from := 0.0) -> Vector3:
	if inside(middle):
		return _free_in_room(middle, radius)
	for attempt in 40:
		var a := randf() * TAU
		var r := lerpf(from, radius, sqrt(randf()))
		var p := on_ground(middle.x + cos(a) * r, middle.z + sin(a) * r)
		var steep := absf(ground(p.x + 1.0, p.z) - p.y) + absf(ground(p.x, p.z + 1.0) - p.y)
		if p.y > 0.6 and steep < 1.1 and not _blocked(p):
			return p
	return on_ground(middle.x, middle.z)


## Whether something solid is within ``room`` metres of a point in the air.
func is_blocked(at: Vector3, room: float) -> bool:
	var ball := PhysicsShapeQueryParameters3D.new()
	ball.shape = SphereShape3D.new()
	ball.shape.radius = room
	ball.transform.origin = at
	return not get_world_3d().direct_space_state.intersect_shape(ball, 1).is_empty()


## How far one sees from ``eye`` that way before something solid, at most ``most`` metres.
func free_way(eye: Vector3, way: Vector3, most: float) -> float:
	var ray := PhysicsRayQueryParameters3D.create(eye, eye + way.normalized() * most)
	var met := get_world_3d().direct_space_state.intersect_ray(ray)
	return eye.distance_to(met.position) if met else most


## Indoors: a point of the room around ``middle``, or of any room but the first when far is fine.
func _free_in_room(middle: Vector3, radius: float) -> Vector3:
	var home := place_at(middle)
	if home.is_empty():
		return middle
	var rooms: Array = home.inside.rooms
	var room: Array = rooms[randi_range(mini(1, rooms.size() - 1), rooms.size() - 1)]
	if radius < 12.0:
		for one: Array in rooms:
			if absf(middle.x - one[0]) <= one[2] * 0.5 and absf(middle.z - one[1]) <= one[3] * 0.5:
				room = one
	var y := float(home.inside.y) + 0.1
	for attempt in 20:
		var p := Vector3(room[0] + (randf() - 0.5) * room[2], y, room[1] + (randf() - 0.5) * room[3])
		if not _blocked(p):
			return p
	return Vector3(room[0], y, room[1])


## The middle of a dungeon's room: 0 is the first, -1 the last.
func room(place_name: String, number := -1) -> Vector3:
	var home := place(place_name)
	if not home.has("inside"):
		return Vector3(home.get("x", 0.0), home.get("y", 0.0), home.get("z", 0.0))
	var one: Array = home.inside.rooms[number]
	return Vector3(one[0], float(home.inside.y) + 0.1, one[1])


func _make_doors(home: Dictionary) -> void:
	for way: String in ["in", "out"]:
		var door := Thing.new()
		door.kind = "door"
		door.item = way
		door.key = home.name
		add_child(door)
		door.global_position = on_ground(home.x, home.z, 0.2) if way == "in" else room(home.name, 0) + Vector3(0, 0, -5.0)


func _blocked(p: Vector3) -> bool:
	for prop: Dictionary in layout.props:
		if absf(prop.p[0] - p.x) < 4.0 and absf(prop.p[2] - p.z) < 4.0 and absf(prop.p[1] - p.y) < 3.5 and not ("floor" in String(prop.asset) or "wall" in String(prop.asset)):
			var reach: float = 5.0 if String(prop.asset).begins_with("house") or String(prop.asset) == "keep" else 1.4
			if Vector2(prop.p[0] - p.x, prop.p[2] - p.z).length() < reach:
				return true
	return false


# ---------------------------------------------------------------- models

## A model as a scene: a library name ("dungeon/chest"), or a path in the project.
func model(asset: String) -> PackedScene:
	if not _models.has(asset):
		_models[asset] = load(Game.model_path(asset))
		if _models[asset] == null:
			push_error("no model %s" % asset)
	return _models[asset]


## Puts a model in the world while playing. Returns its node.
func put(asset: String, x: float, z: float, turn := 0.0, size := 1.0, up := 0.0) -> Node3D:
	return _place_prop({"asset": asset, "p": [x, ground(x, z) + up, z], "r": turn, "s": size * Game.model_scale(asset)})


func _place_prop(prop: Dictionary) -> Node3D:
	var scene := model(prop.asset)
	if scene == null:
		return null
	var node: Node3D = scene.instantiate()
	node.position = Vector3(prop.p[0], prop.p[1], prop.p[2])
	node.rotation_degrees = Vector3(180.0 if prop.get("flip", false) else 0.0, prop.r, 0.0)
	node.scale = Vector3.ONE * float(prop.s)
	add_child(node)
	var far := node.find_child("far", true, false)
	if far:
		far.queue_free()
	var box := AABB()
	for mesh: MeshInstance3D in node.find_children("*", "MeshInstance3D", true, false):
		box = box.merge(mesh.get_aabb())
	var reach := clampf(box.size.length() * float(prop.s) * 55.0, 90.0, 1400.0)
	for mesh: MeshInstance3D in node.find_children("*", "MeshInstance3D", true, false):
		mesh.visibility_range_end = reach
		mesh.visibility_range_end_margin = reach * 0.08
		mesh.gi_mode = GeometryInstance3D.GI_MODE_DISABLED
	if not prop.get("ghost", false):
		_make_solid(node, String(prop.asset))
	var short := String(prop.asset).get_file().to_lower()
	for word: String in LIGHTS:
		if word in short:
			_light(node, LIGHTS[word], box, float(prop.s))
			break
	if "campfire" in short or "torch" in short:
		node.add_child(_flames(0.55 if "campfire" in short else 0.25))
	if prop.has("id"):
		props[prop.id] = node
		node.set_meta("id", prop.id)
	return node


func _make_solid(node: Node3D, asset: String) -> void:
	var body := StaticBody3D.new()
	body.collision_layer = 1
	body.collision_mask = 0
	for mesh: MeshInstance3D in node.find_children("*", "MeshInstance3D", true, false):
		if mesh.is_queued_for_deletion() or mesh.mesh == null:
			continue
		var key := asset + "|" + String(mesh.name)
		if not _shapes.has(key):
			_shapes[key] = mesh.mesh.create_trimesh_shape()
		var shape := CollisionShape3D.new()
		shape.shape = _shapes[key]
		shape.transform = node.global_transform.affine_inverse() * mesh.global_transform
		body.add_child(shape)
	node.add_child(body)


func _light(node: Node3D, kind: Array, box: AABB, size: float) -> void:
	var lamp := OmniLight3D.new()
	lamp.light_color = kind[0]
	lamp.omni_range = kind[1] / size
	lamp.position = Vector3(0, float(kind[2]) / size, box.end.z + 0.5 if "house" in node.name.to_lower() else 0.0)
	lamp.light_energy = 0.0
	lamp.distance_fade_enabled = true
	lamp.distance_fade_begin = 70.0
	lamp.distance_fade_length = 20.0
	lamp.set_meta("flicker", kind[3])
	node.add_child(lamp)
	_night_lights.append(lamp)


func _flames(size: float) -> GPUParticles3D:
	var fire := GPUParticles3D.new()
	fire.amount = 26
	fire.lifetime = 0.8
	fire.position.y = 0.25
	fire.visibility_aabb = AABB(Vector3(-2, -1, -2), Vector3(4, 5, 4))
	var how := ParticleProcessMaterial.new()
	how.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_SPHERE
	how.emission_sphere_radius = size * 0.45
	how.direction = Vector3.UP
	how.spread = 12.0
	how.initial_velocity_min = 0.9
	how.initial_velocity_max = 1.9
	how.gravity = Vector3(0, 1.2, 0)
	how.scale_min = size * 0.5
	how.scale_max = size
	var shrink := CurveTexture.new()
	shrink.curve = Curve.new()
	shrink.curve.add_point(Vector2(0, 0.5))
	shrink.curve.add_point(Vector2(0.25, 1))
	shrink.curve.add_point(Vector2(1, 0))
	how.scale_curve = shrink
	var fade := GradientTexture1D.new()
	fade.gradient = Gradient.new()
	fade.gradient.colors = PackedColorArray([Color(1.0, 0.85, 0.4, 0.9), Color(1.0, 0.35, 0.08, 0.7), Color(0.25, 0.08, 0.05, 0.0)])
	fade.gradient.offsets = PackedFloat32Array([0.0, 0.45, 1.0])
	how.color_ramp = fade
	fire.process_material = how
	var puff := QuadMesh.new()
	var look := StandardMaterial3D.new()
	look.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	look.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	look.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	look.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	look.vertex_color_use_as_albedo = true
	look.albedo_texture = _soft_dot()
	puff.material = look
	fire.draw_pass_1 = puff
	return fire


static func _soft_dot() -> GradientTexture2D:
	var dot := GradientTexture2D.new()
	dot.width = 64
	dot.height = 64
	dot.fill = GradientTexture2D.FILL_RADIAL
	dot.fill_from = Vector2(0.5, 0.5)
	dot.fill_to = Vector2(0.5, 0.0)
	dot.gradient = Gradient.new()
	dot.gradient.colors = PackedColorArray([Color.WHITE, Color(1, 1, 1, 0)])
	return dot


# ---------------------------------------------------------------- building the scene

func _make_sky() -> void:
	_sun = DirectionalLight3D.new()
	_sun.shadow_enabled = true
	_sun.directional_shadow_max_distance = 190.0
	_sun.directional_shadow_blend_splits = true
	_sun.shadow_blur = 1.3
	_sun.light_angular_distance = 0.6
	add_child(_sun)
	_env = Environment.new()
	_env.background_mode = Environment.BG_SKY
	_env.sky = Sky.new()
	_env.sky.radiance_size = Sky.RADIANCE_SIZE_128
	_env.sky.process_mode = Sky.PROCESS_MODE_INCREMENTAL
	_sky = ShaderMaterial.new()
	_sky.shader = preload("res://shaders/sky.gdshader")
	_env.sky.sky_material = _sky
	_env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	_env.ambient_light_sky_contribution = 0.55
	_env.tonemap_mode = Environment.TONE_MAPPER_AGX
	_env.tonemap_exposure = 1.12
	_env.ssao_enabled = true
	_env.ssao_radius = 1.6
	_env.ssao_intensity = 1.8
	_env.glow_enabled = true
	_env.glow_intensity = 0.5
	_env.glow_bloom = 0.04
	_env.adjustment_enabled = true
	_env.adjustment_saturation = 1.14
	_env.adjustment_contrast = 1.05
	_env.fog_enabled = true
	_env.fog_aerial_perspective = 0.75
	_env.fog_sky_affect = 0.0
	if is_realistic():
		_env.adjustment_saturation = 0.94
		_env.adjustment_contrast = 1.1
		_env.ambient_light_sky_contribution = 0.85
		_env.ssao_intensity = 2.4
		_env.glow_intensity = 0.35
		_env.ssil_radius = 4.0
		_env.ssil_intensity = 0.8
		_env.ssr_max_steps = 48
	var holder := WorldEnvironment.new()
	holder.environment = _env
	add_child(holder)


## Whether world.json asks for "style": "realistic".
func is_realistic() -> bool:
	return layout.get("style", "") == "realistic"


func _image(file: String, format: Image.Format) -> Image:
	var size: int = layout.size
	return Image.create_from_data(size, size, false, format, FileAccess.get_file_as_bytes("res://world/" + file))


func _make_ground() -> void:
	terrain = Terrain3D.new()
	terrain.name = "Ground"
	terrain.free_editor_textures = false
	terrain.region_size = Terrain3D.SIZE_1024 if int(layout.size) % 1024 == 0 else Terrain3D.SIZE_512
	terrain.vertex_spacing = layout.spacing
	add_child(terrain)
	terrain.material.world_background = Terrain3DMaterial.NONE
	terrain.material.auto_shader_enabled = false
	terrain.material.dual_scaling_enabled = true
	terrain.material.macro_variation_enabled = false
	terrain.material.projection_enabled = true
	var id := 0
	for texture: String in layout.textures:
		var one := Terrain3DTextureAsset.new()
		one.name = texture
		one.albedo_texture = load("res://assets/ground/%s_albedo.png" % texture)
		one.normal_texture = load("res://assets/ground/%s_normal.png" % texture)
		one.uv_scale = TEXTURE_SCALE.get(texture, 0.15)
		one.detiling_rotation = 0.12
		one.normal_depth = 0.8
		terrain.assets.set_texture_asset(id, one)
		id += 1
	var tones := _image("colour.bin", Image.FORMAT_RGBA8)
	terrain.data.import_images([_image("height.bin", Image.FORMAT_RF), _image("control.bin", Image.FORMAT_RF), tones], Vector3(-half, 0, -half), 0.0, 1.0)
	if RenderingServer.get_video_adapter_type() == RenderingDevice.DEVICE_TYPE_CPU:
		_careful_shader()
	terrain.collision_mode = Terrain3DCollision.DYNAMIC_GAME
	terrain.collision_radius = 128
	terrain.collision_layer = 1


## Terrain3D's shader looks up its table of squares past the end for vertices far outside the world.
## Graphics cards answer 0; the software renderer Ganjalf checks games with crashes. Same picture,
## with every lookup kept inside the table.
func _careful_shader() -> void:
	var code := RenderingServer.shader_get_code(terrain.material.get_shader_rid())
	if code.is_empty():
		return
	var table := RegEx.create_from_string("_region_map\\[\\s*(pos\\.y \\* _region_map_size \\+ pos\\.x)\\s*\\]")
	code = table.sub(code, "_region_map[clamp($1, 0, 1023)]", true)
	var corner := RegEx.create_from_string("_region_locations\\[(layer_index|index\\.z)\\]")
	code = corner.sub(code, "_region_locations[max($1, 0)]", true)
	var careful := Shader.new()
	careful.code = code
	terrain.material.shader_override = careful
	terrain.material.shader_override_enabled = true


func _make_water() -> void:
	var sheet := MeshInstance3D.new()
	sheet.name = "Water"
	var plane := PlaneMesh.new()
	plane.size = Vector2(half * 6.0, half * 6.0)
	sheet.mesh = plane
	var look := ShaderMaterial.new()
	look.shader = preload("res://shaders/water.gdshader")
	sheet.material_override = look
	sheet.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(sheet)
	# The sea bed goes on past the last square of ground.
	var bed := MeshInstance3D.new()
	var floor_ := PlaneMesh.new()
	floor_.size = Vector2(half * 6.0, half * 6.0)
	bed.mesh = floor_
	bed.position.y = -60.5
	var mud := StandardMaterial3D.new()
	mud.albedo_color = Color(0.03, 0.10, 0.14)
	bed.material_override = mud
	bed.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(bed)


func _make_grass() -> void:
	var blade := ArrayMesh.new()
	var points := PackedVector3Array([
		Vector3(-0.045, 0, 0), Vector3(0.045, 0, 0), Vector3(-0.034, 0.45, 0),
		Vector3(0.034, 0.45, 0), Vector3(-0.018, 0.78, 0), Vector3(0.018, 0.78, 0), Vector3(0, 1, 0)])
	var up := PackedVector3Array()
	up.resize(7)
	up.fill(Vector3.UP)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = points
	arrays[Mesh.ARRAY_NORMAL] = up
	arrays[Mesh.ARRAY_INDEX] = PackedInt32Array([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6])
	blade.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var look := ShaderMaterial.new()
	look.shader = preload("res://shaders/grass.gdshader")
	look.set_shader_parameter("height_map", ImageTexture.create_from_image(_image("height.bin", Image.FORMAT_RF)))
	look.set_shader_parameter("ground_map", ImageTexture.create_from_image(_image("ground.bin", Image.FORMAT_L8)))
	look.set_shader_parameter("tone_map", ImageTexture.create_from_image(_image("colour.bin", Image.FORMAT_RGBA8)))
	look.set_shader_parameter("half_size", half)
	var wanted: Variant = Game.land.get("nature", {}).get("grass", true)
	var colours: Dictionary = wanted if wanted is Dictionary else {}
	var low := Color(String(colours.get("low", "3b5921")))
	var top := Color(String(colours.get("top", "99bd52")))
	if is_realistic():  # greens of a field, not of a drawing
		low = low.lerp(Color("2e3a1a"), 0.55)
		top = top.lerp(Color("7d8248"), 0.6)
	look.set_shader_parameter("low_colour", low)
	look.set_shader_parameter("top_colour", top)
	if colours.has("height"):
		look.set_shader_parameter("blade", float(colours.height))
	blade.surface_set_material(0, look)
	_grass = MultiMeshInstance3D.new()
	_grass.name = "Grass"
	_grass.multimesh = MultiMesh.new()
	_grass.multimesh.transform_format = MultiMesh.TRANSFORM_3D
	_grass.multimesh.mesh = blade
	_grass.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_grass.custom_aabb = AABB(Vector3(-half, -100, -half), Vector3(half * 2, 2000, half * 2))
	_grass.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
	add_child(_grass)
	set_grass(60000)


## How many blades grow around the player (0 for none).
func set_grass(count: int) -> void:
	var wanted: Variant = Game.land.get("nature", {}).get("grass", true)
	if wanted is bool and not wanted:
		count = 0
	var field := _grass.multimesh
	field.instance_count = count
	for i in count:
		field.set_instance_transform(i, Transform3D.IDENTITY)


func _make_falling() -> void:
	_rain = _falling(2600, Vector2(0.018, 0.75), Color(0.72, 0.8, 0.92, 0.32), 21.0, 0.75)
	_snow = _falling(1500, Vector2(0.07, 0.07), Color(1, 1, 1, 0.85), 2.4, 5.0)


func _falling(amount: int, size: Vector2, colour: Color, speed: float, life: float) -> GPUParticles3D:
	var fall := GPUParticles3D.new()
	fall.amount = amount
	fall.lifetime = life
	fall.preprocess = life
	fall.emitting = false
	fall.visible = false
	fall.visibility_aabb = AABB(Vector3(-22, -18, -22), Vector3(44, 34, 44))
	var how := ParticleProcessMaterial.new()
	how.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
	how.emission_box_extents = Vector3(18, 1, 18)
	how.direction = Vector3(0.12, -1, 0.06)
	how.spread = 3.0 if speed > 10.0 else 22.0
	how.initial_velocity_min = speed * 0.85
	how.initial_velocity_max = speed
	how.gravity = Vector3.ZERO
	fall.process_material = how
	var drop := QuadMesh.new()
	drop.size = size
	var look := StandardMaterial3D.new()
	look.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	look.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	look.albedo_color = colour
	look.billboard_mode = BaseMaterial3D.BILLBOARD_FIXED_Y
	if size.x == size.y:
		look.albedo_texture = _soft_dot()
	drop.material = look
	fall.draw_pass_1 = drop
	fall.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(fall)
	return fall


# ---------------------------------------------------------------- every frame

func _process(delta: float) -> void:
	if player == null:
		return
	if day_minutes > 0.0 and not get_tree().paused:
		hour += delta * 24.0 / (day_minutes * 60.0)
		if hour >= 24.0:
			hour -= 24.0
			day += 1
	_mix_weather(1.0 - exp(-delta * 0.35))
	_light_sky()
	var eye := get_viewport().get_camera_3d()
	if eye:
		RenderingServer.global_shader_parameter_set(&"eye", eye.global_position)
		_rain.global_position = eye.global_position + Vector3(0, 10, 0)
		_snow.global_position = eye.global_position + Vector3(0, 8, 0)
	var feet := player.global_position
	RenderingServer.global_shader_parameter_set(&"walker", Vector4(feet.x, feet.y, feet.z, 1.0))
	stream(false)


func _mix_weather(t: float) -> void:
	var goal: Dictionary = {
		"clear": {"cover": 0.3, "storm": 0.0, "fog": 0.0006, "wet": 0.0, "wind": 0.6},
		"cloudy": {"cover": 0.75, "storm": 0.25, "fog": 0.0011, "wet": 0.0, "wind": 0.9},
		"fog": {"cover": 0.7, "storm": 0.3, "fog": 0.012, "wet": 0.0, "wind": 0.25},
		"rain": {"cover": 0.95, "storm": 0.7, "fog": 0.0032, "wet": 1.0, "wind": 1.3},
		"storm": {"cover": 1.0, "storm": 1.0, "fog": 0.0048, "wet": 1.0, "wind": 2.1},
		"snow": {"cover": 0.9, "storm": 0.35, "fog": 0.0045, "wet": 0.0, "wind": 0.7},
	}.get(weather, {})
	for key: String in goal:
		_mix[key] = lerpf(_mix[key], goal[key], t)
	var roof := player != null and inside(player.global_position)
	_rain.emitting = weather in ["rain", "storm"] and not roof
	_rain.visible = _rain.emitting
	_snow.emitting = weather == "snow" and not roof
	_snow.visible = _snow.emitting
	RenderingServer.global_shader_parameter_set(&"wind", _mix.wind)
	_sky.set_shader_parameter("cover", _mix.cover)
	_sky.set_shader_parameter("storm", _mix.storm)
	_env.fog_density = _mix.fog
	Sfx.ambience(0.0 if roof else _mix.wet, 0.0 if roof else _mix.wind, is_night() or roof)


func _light_sky() -> void:
	var a := (hour - 6.0) / 24.0 * TAU
	var way := Vector3(cos(a) * 0.85, sin(a), 0.42 + 0.1 * cos(a)).normalized()
	_sky.set_shader_parameter("sun_way", way)
	var light := smoothstep(-0.08, 0.2, way.y)
	var low := exp(-pow((way.y - 0.04) * 5.5, 2.0))
	var shine := way if way.y > -0.06 else (-way + Vector3(0.25, 0.1, 0.3)).normalized()
	if absf(shine.dot(Vector3.UP)) < 0.999:
		_sun.look_at_from_position(Vector3.ZERO, -shine)
	var dim := 1.0 - 0.72 * float(_mix.storm)
	if way.y > -0.06:
		_sun.light_energy = 1.75 * light * dim
		_sun.light_color = Color(1.0, 0.95, 0.86).lerp(Color(1.0, 0.56, 0.28), low)
	else:
		_sun.light_energy = 0.28 * smoothstep(-0.06, -0.16, way.y) * dim
		_sun.light_color = Color(0.55, 0.68, 1.0)
	_env.ambient_light_color = Color(0.20, 0.27, 0.46).lerp(Color(0.66, 0.74, 0.86), light).lerp(Color(0.72, 0.58, 0.60), low * 0.5)
	_env.ambient_light_energy = lerpf(1.25, 1.0, light)
	var haze := Color(0.045, 0.065, 0.12).lerp(Color(0.66, 0.79, 0.9), light).lerp(Color(0.86, 0.55, 0.36), low * 0.35)
	_env.fog_light_color = haze.lerp(Color(0.42, 0.46, 0.5) * lerpf(0.12, 1.0, light), float(_mix.storm) * 0.8)
	_env.fog_sun_scatter = 0.16 * light
	var glow := 1.0 - smoothstep(-0.02, 0.22, way.y)
	if player and inside(player.global_position):
		_sun.light_energy = 0.0
		_env.background_mode = Environment.BG_COLOR
		_env.background_color = Color(0.012, 0.014, 0.022)
		_env.ambient_light_sky_contribution = 0.0
		_env.ambient_light_color = Color(0.36, 0.42, 0.62)
		_env.ambient_light_energy = 0.42
		_env.fog_light_color = Color(0.02, 0.025, 0.04)
		_env.fog_density = 0.018
		glow = 1.0
	elif _env.background_mode != Environment.BG_SKY:
		_env.background_mode = Environment.BG_SKY
		_env.ambient_light_sky_contribution = 0.55
	var t := Time.get_ticks_msec() * 0.001
	for lamp: OmniLight3D in _night_lights:
		if is_instance_valid(lamp):
			var beat := 1.0 + (sin(t * 9.0 + lamp.get_instance_id() % 17) * 0.14 + sin(t * 23.0) * 0.07 if lamp.get_meta("flicker") else 0.0)
			lamp.light_energy = (0.5 if lamp.get_meta("flicker") else 0.0) * beat + glow * 2.6 * beat
			lamp.visible = lamp.light_energy > 0.02


## Shows the plants around the player and lets go of the ones left behind.
func stream(all: bool) -> void:
	var cell: float = layout.cell
	var here := Vector2i(floori((player.global_position.x + half) / cell), floori((player.global_position.z + half) / cell))
	if here != _last:
		_last = here
		_queue.clear()
		var near := ceili(NEAR / cell) + 1
		var far := ceili(720.0 / (cell * BLOCK))
		var middle := Vector2i(floori(float(here.x) / BLOCK), floori(float(here.y) / BLOCK))
		for x in range(-near, near + 1):
			for z in range(-near, near + 1):
				var key := here + Vector2i(x, z)
				if not _cells.has(key):
					_queue.append([maxi(absi(x), absi(z)), key, true])
		for x in range(-far, far + 1):
			for z in range(-far, far + 1):
				var key := middle + Vector2i(x, z)
				if not _blocks.has(key):
					_queue.append([maxi(absi(x), absi(z)) * 2 + 1, key, false])
		_queue.sort_custom(func(a: Array, b: Array) -> bool: return a[0] > b[0])
		for key: Vector2i in _cells.keys():
			if maxi(absi(key.x - here.x), absi(key.y - here.y)) > near + 1:
				for node: Node in _cells[key]:
					node.queue_free()
				_cells.erase(key)
		for key: Vector2i in _blocks.keys():
			if maxi(absi(key.x - middle.x), absi(key.y - middle.y)) > far + 1:
				for node: Node in _blocks[key]:
					node.queue_free()
				_blocks.erase(key)
	var until := Time.get_ticks_usec() + 2500
	while not _queue.is_empty() and (all or Time.get_ticks_usec() < until):
		var next: Array = _queue.pop_back()
		if next[2]:
			_cells[next[1]] = _grow(next[1], 1, true)
		else:
			_blocks[next[1]] = _grow(next[1] * BLOCK, BLOCK, false)


func _grow(corner: Vector2i, side: int, near: bool) -> Array:
	var rows: Dictionary = {}
	for x in side:
		for z in side:
			for run: Array in layout.plant_cells.get("%d,%d" % [corner.x + x, corner.y + z], []):
				var data := _plants.slice(int(run[1]) * 20, (int(run[1]) + int(run[2])) * 20).to_float32_array()
				if rows.has(int(run[0])):
					rows[int(run[0])].append_array(data)
				else:
					rows[int(run[0])] = data
	var made: Array = []
	var cell: float = layout.cell
	var at := Vector3((corner.x + side * 0.5) * cell - half, 0, (corner.y + side * 0.5) * cell - half)
	var body: StaticBody3D = null
	for kind: int in rows:
		var one: Dictionary = _kinds[kind]
		if not near and float(one.far) <= NEAR + 20.0:
			continue
		var mesh := _plant_mesh(one, near)
		if mesh == null:
			continue
		var data: PackedFloat32Array = rows[kind]
		var count := data.size() / 5
		var buffer := PackedFloat32Array()
		buffer.resize(count * 12)
		var low := INF
		var high := -INF
		for i in count:
			var s := data[i * 5 + 4] * float(one.size)
			var c := cos(data[i * 5 + 3]) * s
			var n := sin(data[i * 5 + 3]) * s
			var y := data[i * 5 + 1]
			low = minf(low, y)
			high = maxf(high, y)
			var k := i * 12
			buffer[k] = c
			buffer[k + 2] = n
			buffer[k + 3] = data[i * 5] - at.x
			buffer[k + 5] = s
			buffer[k + 7] = y
			buffer[k + 8] = -n
			buffer[k + 10] = c
			buffer[k + 11] = data[i * 5 + 2] - at.z
			if near and float(one.solid) > 0.0:
				if body == null:
					body = StaticBody3D.new()
					body.collision_layer = 1
					body.collision_mask = 0
					body.position = at
				var trunk := CollisionShape3D.new()
				var tube := CylinderShape3D.new()
				tube.radius = float(one.solid) * s
				tube.height = 4.0 if float(one.wind) > 0.0 else 1.4 * s
				trunk.shape = tube
				trunk.position = Vector3(data[i * 5] - at.x, y + tube.height * 0.4, data[i * 5 + 2] - at.z)
				body.add_child(trunk)
		var many := MultiMesh.new()
		many.transform_format = MultiMesh.TRANSFORM_3D
		many.mesh = mesh
		many.instance_count = count
		many.buffer = buffer
		var node := MultiMeshInstance3D.new()
		node.multimesh = many
		node.position = at
		var pad := mesh.get_aabb().size.length() * 1.5
		node.custom_aabb = AABB(Vector3(-cell * side * 0.5 - pad, low - pad, -cell * side * 0.5 - pad), Vector3(cell * side + pad * 2, high - low + pad * 2, cell * side + pad * 2))
		node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if near and one.shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(node)
		made.append(node)
	if body:
		add_child(body)
		made.append(body)
	return made


func _plant_mesh(one: Dictionary, near: bool) -> Mesh:
	var key := "%s|%s|%s" % [one.asset, near, one.far]
	if _models.has(key):
		return _models[key]
	var scene := model(one.asset)
	if scene == null:
		return null
	var node := scene.instantiate()
	var light := node.find_child("far", true, false) as MeshInstance3D
	var full: MeshInstance3D = null
	for mesh: MeshInstance3D in node.find_children("*", "MeshInstance3D", true, false):
		if mesh != light and full == null:
			full = mesh
	if node is MeshInstance3D and full == null:
		full = node
	var from: MeshInstance3D = full if near or light == null else light
	var mesh: Mesh = from.mesh.duplicate()
	for i in mesh.get_surface_count():
		var was := mesh.surface_get_material(i) as BaseMaterial3D
		var look := ShaderMaterial.new()
		look.shader = preload("res://shaders/plant.gdshader")
		var cut := was != null and was.transparency != BaseMaterial3D.TRANSPARENCY_DISABLED
		look.set_shader_parameter("leaves", cut)
		if was and was.albedo_texture:
			look.set_shader_parameter("picture", was.albedo_texture)
		if was and not was.vertex_color_use_as_albedo:
			look.set_shader_parameter("plain", was.albedo_color)
		if was and was.normal_enabled and was.normal_texture and was.roughness_texture:
			look.set_shader_parameter("relief", was.normal_texture)
			look.set_shader_parameter("wear", was.roughness_texture)
			look.set_shader_parameter("real", true)
		look.set_shader_parameter("sway", one.wind)
		look.set_shader_parameter("tall", maxf(mesh.get_aabb().end.y, 0.3))
		look.set_shader_parameter("from_m", 0.0 if near else NEAR)
		look.set_shader_parameter("to_m", minf(NEAR, one.far) if near else float(one.far))
		mesh.surface_set_material(i, look)
	node.free()
	_models[key] = mesh
	return mesh
