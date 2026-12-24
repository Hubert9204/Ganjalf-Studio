extends Node
## Lets Ganjalf try the game and photograph it: asleep unless the game is started with
## ``-- --probe=<job.json>``. Players never see it. Steps:
##   {"do": "shot", "name": "a"}                              what the player sees now
##   {"do": "hold", "keys": ["ui_right"], "seconds": 2}       input actions held down
##   {"do": "press", "key": "ui_accept"}                      an action, or a key such as "Space"
##   {"do": "click", "at": [640, 360]}                        the left mouse button
##   {"do": "wait", "seconds": 1}
##   {"do": "call", "code": "scene.score"}                    any expression; scene is the main scene
##   {"do": "model", "name": "m", "asset": "assets/models/x.glb", "animation": "Run"}

var active := false
var _job: Dictionary = {}
var _notes: Array = []


func _enter_tree() -> void:
	for word: String in OS.get_cmdline_user_args():
		if word.begins_with("--probe="):
			active = true
			_job = JSON.parse_string(FileAccess.get_file_as_string(word.trim_prefix("--probe=")))
	if active:
		process_mode = Node.PROCESS_MODE_ALWAYS


func _ready() -> void:
	if active:
		_draw_world(false)
		_run.call_deferred()


func _run() -> void:
	await _pass(0.5)
	for step: Dictionary in _job.steps:
		await _step(step)
	print("@@GANJALF-GAME@@", JSON.stringify({
		"ok": true, "notes": _notes, "nodes": get_tree().get_node_count(),
		"scene": str(get_tree().current_scene.scene_file_path) if get_tree().current_scene else ""}))
	get_tree().quit()


## Drawing is by far the slowest part here (no graphics card is used), so only pictures draw.
func _draw_world(yes: bool) -> void:
	RenderingServer.render_loop_enabled = yes
	get_tree().root.disable_3d = not yes


func _pass(seconds: float) -> void:
	var until := Engine.get_physics_frames() + maxi(int(seconds * Engine.physics_ticks_per_second), 1)
	while Engine.get_physics_frames() < until:
		await get_tree().physics_frame


func _event(key: String, down: bool) -> void:
	if InputMap.has_action(key):
		var act := InputEventAction.new()
		act.action = key
		act.pressed = down
		Input.parse_input_event(act)
		return
	var code := OS.find_keycode_from_string(key)
	if code == KEY_NONE:
		_notes.append("there is no action or key called %s" % key)
		return
	var event := InputEventKey.new()
	event.keycode = code
	event.physical_keycode = code
	event.pressed = down
	Input.parse_input_event(event)


func _step(step: Dictionary) -> void:
	match step.do:
		"shot":
			await _picture(step.name)
		"model":
			await _model(step)
		"hold":
			for key: String in step.keys:
				_event(key, true)
			await _pass(float(step.get("seconds", 1.0)))
			for key: String in step.keys:
				_event(key, false)
			await _pass(0.1)
		"press":
			_event(step.key, true)
			await _pass(0.08)
			_event(step.key, false)
			await _pass(float(step.get("seconds", 0.3)))
		"click":
			for down: bool in [true, false]:
				var click := InputEventMouseButton.new()
				click.button_index = MOUSE_BUTTON_LEFT
				click.pressed = down
				click.position = Vector2(step.at[0], step.at[1])
				click.global_position = click.position
				Input.parse_input_event(click)
				await _pass(0.08)
		"wait":
			await _pass(float(step.get("seconds", 1.0)))
		"gallery":
			await _gallery(step)
		"call":
			await _call(step.code, {"scene": get_tree().current_scene})
			await _pass(0.1)
		_:
			_notes.append("unknown step: %s" % step.do)


## Runs a line of code, or several (parted by newlines or by ";"), and notes what they give back.
func _call(code: String, given: Dictionary) -> void:
	var several := RegEx.create_from_string("[\\n;]|^\\s*(var|for|while|if|return|await)\\b|[^=!<>]=[^=]")
	if several.search(code) == null:
		var said := Expression.new()
		if said.parse(code, given.keys()) == OK:
			var result: Variant = said.execute(given.values(), self, false)
			if not said.has_execute_failed():
				if result != null:
					_notes.append("%s = %s" % [code, str(result).left(300)])
				return
		# An expression does not know the engine's own names (JSON, Input): a script does.
		code = "return " + code.strip_edges()
	var script := GDScript.new()
	var names: Array = given.keys().filter(func(n: String) -> bool: return n == "scene")
	script.source_code = "extends RefCounted\n@warning_ignore_start(\"unused_parameter\")\nfunc get_tree() -> SceneTree:\n\treturn Engine.get_main_loop()\nfunc run(%s) -> Variant:\n\t%s\n\treturn null\n" % [", ".join(names), code.strip_edges().replace("\n", "\n\t")]
	if script.reload() != OK:
		_notes.append("%s: does not compile, see the errors" % code)
		return
	var back: Variant = await script.new().callv("run", names.map(func(n: String) -> Variant: return given[n]))
	if back != null:
		_notes.append("%s = %s" % [code, str(back).left(300)])
	elif "\n" in code or ";" in code:
		_notes.append("%s: ran and gave nothing back; to see a value end with: return <value>" % code.left(120))


func _picture(called: String) -> void:
	var size: Array = _job.get("size", [1280, 720])
	get_window().size = Vector2i(int(size[0]), int(size[1]))
	await get_tree().process_frame
	_draw_world(true)
	for i in 4:
		await RenderingServer.frame_post_draw
	var picture := get_viewport().get_texture().get_image()
	_notes.append({
		"shot": called,
		"draw_calls": RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME),
		"triangles": RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME)})
	_draw_world(false)
	picture.save_png("%s/%s.png" % [_job.out, called])


## A model on a plain stage, seen from the front, the side and behind.
func _model(step: Dictionary) -> void:
	var scene: PackedScene = load("res://" + String(step.asset).trim_prefix("res://"))
	if scene == null:
		_notes.append("cannot open %s" % step.asset)
		return
	var was := get_viewport().get_camera_3d()
	var stage := Node3D.new()
	get_tree().root.add_child(stage)
	stage.global_position = Vector3(0, 3000, 0)
	var wide := 0.2
	var tall := 0.2
	var zoom: float = maxf(step.get("zoom", 1.0), 1.0)  ## closer, on the upper part: a face, a hilt
	var made: Array[Node3D] = []
	for turn: float in [25.0, 115.0, 205.0]:
		var one: Node3D = scene.instantiate()
		stage.add_child(one)
		one.rotation_degrees.y = turn
		made.append(one)
		_hands(one, step.get("hold", []))
		for mesh: MeshInstance3D in one.find_children("*", "MeshInstance3D", true, false):
			if mesh.name == "far":
				mesh.visible = false
				continue
			var box := mesh.get_aabb()
			wide = maxf(wide, maxf(box.size.x, box.size.z))
			tall = maxf(tall, box.end.y)
		var anim := one.find_child("AnimationPlayer", true, false) as AnimationPlayer
		var wanted: String = step.get("animation", "")
		if anim and anim.has_animation(wanted):
			anim.play(wanted)
			anim.seek(anim.get_animation(wanted).length * float(made.size()) / 4.0, true)
			anim.pause()
	for i in 3:
		made[i].position.x = (i - 1) * wide * 1.35 / zoom
	var eye := Camera3D.new()
	stage.add_child(eye)
	eye.fov = 32
	_studio(stage, eye)
	var reach := maxf(wide * 2.4, tall * 1.3) / (2.0 * tan(deg_to_rad(16.0))) + wide * 0.5
	eye.position = Vector3(0, tall * 0.62 + reach * 0.22, reach)
	var aim := Vector3(0, tall * 0.46, 0)
	if zoom > 1.0:
		aim.y = tall * (1.0 - 0.4 / zoom)
		eye.position = Vector3(0, aim.y + 0.04 * tall, reach / zoom)
	eye.look_at(stage.global_position + aim)
	eye.make_current()
	await _picture(step.name)
	if was:
		was.make_current()
	stage.queue_free()


## A character carries everything it can hold: only what is named stays in its hands.
func _hands(node: Node, hold: Array) -> void:
	for slot: Node in node.find_children("handslot*", "", true, false):
		for held: Node in slot.get_children():
			if held is Node3D:
				held.visible = held.name in hold


## The light every picture of a model is taken in: a sun, and a sky for metal and glass to reflect.
func _studio(stage: Node3D, eye: Camera3D) -> void:
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-45, 30, 0)
	sun.shadow_enabled = true
	stage.add_child(sun)
	eye.environment = Environment.new()
	eye.environment.background_mode = Environment.BG_COLOR
	eye.environment.background_color = Color(0.42, 0.45, 0.48)
	eye.environment.sky = Sky.new()
	eye.environment.sky.sky_material = ProceduralSkyMaterial.new()
	eye.environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	eye.environment.ambient_light_energy = 0.9
	eye.environment.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	eye.environment.tonemap_mode = Environment.TONE_MAPPER_FILMIC


## What a model takes up, once it stands; its far version is hidden.
func _extent(one: Node3D) -> AABB:
	var box := AABB()
	for mesh: MeshInstance3D in one.find_children("*", "MeshInstance3D", true, false):
		if mesh.name == "far":
			mesh.visible = false
			continue
		var part := mesh.get_aabb() if mesh.skin else one.global_transform.affine_inverse() * mesh.global_transform * mesh.get_aabb()
		box = part if box.size == Vector3.ZERO else box.merge(part)
	return box


## Several models side by side, each as large as its cell, with its name and its real height.
func _gallery(step: Dictionary) -> void:
	var was := get_viewport().get_camera_3d()
	var stage := Node3D.new()
	get_tree().root.add_child(stage)
	stage.global_position = Vector3(0, 3000, 0)
	var words := CanvasLayer.new()
	stage.add_child(words)
	var size: Array = _job.get("size", [1280, 720])
	var rows := ceili(step.assets.size() / 4.0)
	var eye := Camera3D.new()
	stage.add_child(eye)
	_studio(stage, eye)
	eye.projection = Camera3D.PROJECTION_ORTHOGONAL
	eye.size = rows * 1.25
	eye.rotation_degrees = Vector3(-14, 0, 0)
	eye.position = eye.basis.z * 20.0
	var unit := float(size[1]) / eye.size
	# The words are laid out on the project's canvas, not on the window's pixels: with one row of models
	# they were drawn half as far apart as the models, each under somebody else.
	get_window().size = Vector2i(int(size[0]), int(size[1]))
	await get_tree().process_frame
	var pixel := get_viewport().get_visible_rect().size.x / float(size[0])
	for i: int in step.assets.size():
		var scene: PackedScene = load(step.assets[i])
		if scene == null:
			continue
		var cell := Node3D.new()
		stage.add_child(cell)
		var one: Node3D = scene.instantiate()
		cell.add_child(one)
		_hands(one, [])
		var box := _extent(one)
		var anim := one.find_child("AnimationPlayer", true, false) as AnimationPlayer
		if anim and anim.has_animation("Idle"):
			anim.play("Idle")
			anim.advance(0.3)
			anim.pause()
		one.position = -box.get_center()
		cell.scale = Vector3.ONE / maxf(maxf(Vector2(box.size.x, box.size.z).length() * 1.02, box.size.y * 1.15), 0.001)
		cell.rotation_degrees.y = 28.0
		var at := Vector2((i % 4 - 1.5) * float(size[0]) / 4.0 / unit, (rows * 0.5 - floori(i / 4.0) - 0.5) * 1.25 + 0.06)
		cell.position = eye.basis.x * at.x + eye.basis.y * at.y
		var label := Label.new()
		label.text = "%s  %.1f m" % [step.labels[i], box.size.y]
		label.add_theme_font_size_override("font_size", roundi(17 * pixel))
		label.add_theme_constant_override("outline_size", roundi(6 * pixel))
		label.add_theme_color_override("font_outline_color", Color.BLACK)
		words.add_child(label)
		label.position = pixel * Vector2((i % 4) * float(size[0]) / 4.0 + 12.0, (floori(i / 4.0) + 1) * float(size[1]) / rows - 30.0)
	eye.make_current()
	await _picture(step.name)
	if was:
		was.make_current()
	stage.queue_free()
