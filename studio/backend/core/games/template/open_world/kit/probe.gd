extends Node
## Lets Ganjalf try the game and photograph it: asleep unless the game is started with
## ``-- --probe=<job.json>``. Players never see it.
##
## The job: {"out": folder, "size": [w, h], "steps": [...]}. A step is one of
##   {"do": "shot", "name": "a", "at": [x, z] or "Place name", "from": metres, "up": metres,
##    "turn": degrees, "hour": 0..24, "weather": "clear"}   a picture of a spot
##   {"do": "shot", "name": "b", "view": "player"}           what the player sees
##   {"do": "goto", "at": ... }   {"do": "look", "turn": degrees}
##   {"do": "hold", "keys": ["forward", "run"], "seconds": 2}
##   {"do": "press", "key": "attack"}
##   {"do": "wait", "seconds": 1}   {"do": "start"}   {"do": "screen", "what": "bag"}
##   {"do": "call", "code": "Game.give(\"coin\", 3)"}         any expression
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
	if not active:
		return
	Game.settings = {"quality": "medium", "volume": 0.0, "mouse": 1.0, "fullscreen": false}
	_draw_world(false)
	_run.call_deferred()


func _run() -> void:
	var before := Time.get_ticks_msec()
	while Game.world == null or Game.hud == null:
		if Time.get_ticks_msec() - before > 60000:
			_end({"ok": false, "error": "the world did not start in a minute"})
			return
		await get_tree().process_frame
	await _pass(0.3)
	var loaded := Time.get_ticks_msec() - before
	var only_models: bool = _job.steps.all(func(s: Dictionary) -> bool: return s.do == "model")
	if not only_models:
		Game.start_new()
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	Game.world.day_minutes = 0.0
	for step: Dictionary in _job.steps:
		await _step(step)
	var who := Game.player
	_end({
		"ok": true, "load_ms": loaded, "notes": _notes,
		"player": {"at": [snappedf(who.global_position.x, 0.1), snappedf(who.global_position.y, 0.1), snappedf(who.global_position.z, 0.1)], "health": roundi(who.health), "alive": who.alive, "on_floor": who.is_on_floor(), "place": Game.world.place_at(who.global_position).get("name", "")},
		"items": Game.items, "quests": Game.quests, "flags": Game.flags,
		"creatures_near": get_tree().get_nodes_in_group("creatures").size(), "people": Game.people.keys(), "friends": Game.friends.keys(),
		"nodes": get_tree().get_node_count(),
	})


func _end(report: Dictionary) -> void:
	print("@@GANJALF-GAME@@", JSON.stringify(report))
	get_tree().quit()


## Drawing is by far the slowest part here (no graphics card is used), so only pictures draw.
func _draw_world(yes: bool) -> void:
	RenderingServer.render_loop_enabled = yes
	get_tree().root.disable_3d = not yes


## Lets the game run for some seconds without drawing.
func _pass(seconds: float) -> void:
	var until := Engine.get_physics_frames() + maxi(int(seconds * Engine.physics_ticks_per_second), 1)
	while Engine.get_physics_frames() < until:
		await get_tree().physics_frame


func _spot(at: Variant) -> Vector3:
	if at is String:
		var place := Game.world.place(at)
		if place.has("inside"):
			return Game.world.room(at, 1)
		if place:
			return Vector3(place.x, place.y, place.z)
		if Game.people.has(at):
			return Game.people[at].global_position
		_notes.append("there is no place or person called %s" % at)
		return Game.player.global_position
	return Game.world.on_ground(float(at[0]), float(at[-1]))


func _step(step: Dictionary) -> void:
	match step.do:
		"shot":
			await _shot(step)
		"model":
			await _model(step)
		"goto":
			var spot := _spot(step.at)
			Game.player.global_position = Game.world.free_spot(spot, 5.0, 2.0) + Vector3(0, 0.4, 0) if step.at is String else spot + Vector3(0, 0.4, 0)
			Game.player.velocity = Vector3.ZERO
			Game.world.stream(true)
			await _pass(0.6)
		"look":
			Game.player.look(float(step.get("turn", 0.0)), float(step.get("pitch", -12.0)))
		"start":
			Game.start_new()
			await _pass(0.2)
		"hold":
			for key: String in step.keys:
				Input.action_press(key)
			await _pass(float(step.get("seconds", 1.0)))
			for key: String in step.keys:
				Input.action_release(key)
			await _pass(0.1)
		"press":
			var event := InputEventAction.new()
			event.action = step.key
			event.pressed = true
			Input.parse_input_event(event)
			await _pass(0.08)
			event = InputEventAction.new()
			event.action = step.key
			event.pressed = false
			Input.parse_input_event(event)
			await _pass(float(step.get("seconds", 0.5)))
		"wait":
			await _pass(float(step.get("seconds", 1.0)))
		"talk":
			await _talk(str(step.to), int(step.get("choice", 0)))
		"screen":
			Game.hud.show_screen(step.what)
		"call":
			await _call(step.code, {"Game": Game, "Sfx": Sfx})
			await _pass(0.1)
		_:
			_notes.append("unknown step: %s" % step.do)


## A whole conversation, as the player would have it: every line, then the choice.
func _talk(id: String, choice: int) -> void:
	if not Game.people.has(id):
		_notes.append("talk: nobody is called %s" % id)
		return
	Game.player.global_position = Game.world.free_spot(Game.people[id].global_position, 3.0, 1.0) + Vector3(0, 0.3, 0)
	await _pass(0.3)
	Game.talk(id)
	var said: Array = []
	for i in 60:
		if not Game.hud._box:
			break
		var now: Dictionary = Game.hud._said
		said.append(str(now.lines[now.at]))
		if now.at >= now.lines.size() - 1 and not now.choices.is_empty():
			said.append("> %s" % now.choices[clampi(choice, 0, now.choices.size() - 1)])
			Game.hud._choose(clampi(choice, 0, now.choices.size() - 1))
		else:
			Game.hud._next_line()
		await _pass(0.15)
	_notes.append("%s: %s" % [id, " / ".join(said) if said else "opened no conversation"])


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


func _shot(step: Dictionary) -> void:
	if step.has("hour"):
		Game.world.hour = float(step.hour)
	if step.has("weather"):
		Game.world.weather = step.weather
		Game.world._mix_weather(1.0)
	var own: Camera3D = null
	if step.get("view", "") != "player" and step.has("at"):
		var middle := _spot(step.at)
		var a := deg_to_rad(float(step.get("turn", 30.0)))
		var far := float(step.get("from", 22.0))
		var from := middle + Vector3(sin(a) * far, float(step.get("up", far * 0.35)), cos(a) * far)
		if not Game.world.inside(middle):
			from.y = maxf(from.y, Game.world.ground(from.x, from.z) + 1.6)
		own = Camera3D.new()
		own.far = 6000.0
		own.fov = float(step.get("fov", 60.0))
		get_tree().root.add_child(own)
		own.look_at_from_position(from, middle + Vector3(0, float(step.get("aim", 1.5)), 0))
		Game.hud.visible = false
		Game.player.global_position = Game.world.free_spot(middle, 6.0, 3.0) + Vector3(0, 0.3, 0)
		Game.world.terrain.set_camera(own)
		await _pass(0.5)
		own.make_current()
		Game.world.stream(true)
	await _draw(step.name)
	if own:
		Game.player.camera.make_current()
		Game.world.terrain.set_camera(Game.player.camera)
		own.queue_free()
		Game.hud.visible = true


func _draw(called: String) -> void:
	var size: Array = _job.get("size", [1280, 720])
	get_window().size = Vector2i(int(size[0]), int(size[1]))
	await get_tree().process_frame
	_draw_world(true)
	for i in int(_job.get("frames", 4)):
		await RenderingServer.frame_post_draw
	var picture := get_viewport().get_texture().get_image()
	var info := {
		"shot": called,
		"draw_calls": RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME),
		"triangles": RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME),
		"video_memory_mb": RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED) / 1048576,
	}
	_draw_world(false)
	picture.save_png("%s/%s.png" % [_job.out, called])
	_notes.append(info)


## A model on a plain stage, seen from the front, the side and behind. With "hold" a person carries only
## that, as in the game; without, everything the model has.
func _model(step: Dictionary) -> void:
	var stage := Node3D.new()
	get_tree().root.add_child(stage)
	stage.global_position = Vector3(0, 3000, 0)
	var scene: PackedScene = Game.world.model(step.asset)
	if scene == null:
		_notes.append("cannot open %s" % step.asset)
		return
	var size := 0.0
	var tall := 0.0
	var made: Array[Node3D] = []
	for turn: float in [25.0, 115.0, 205.0]:
		var one: Node3D = Actor.dress(step.asset, step.hold, step.get("tint", "")) if step.has("hold") else scene.instantiate()
		stage.add_child(one)
		one.rotation_degrees.y = turn
		made.append(one)
		var light := one.find_child("far", true, false) as Node3D
		if light:
			light.visible = false
		var box := AABB()
		for mesh: MeshInstance3D in one.find_children("*", "MeshInstance3D", true, false):
			box = box.merge(mesh.global_transform.affine_inverse().inverse() * mesh.get_aabb())
		for mesh: MeshInstance3D in one.find_children("*", "MeshInstance3D", true, false):
			var b := mesh.get_aabb()
			size = maxf(size, maxf(b.size.x, b.size.z))
			tall = maxf(tall, b.end.y)
		var anim := one.find_child("AnimationPlayer", true, false) as AnimationPlayer
		if anim:
			var wanted: String = step.get("animation", "")
			if wanted and anim.has_animation(wanted):
				anim.play(wanted)
				anim.seek(anim.get_animation(wanted).length * float(made.size()) / 4.0, true)
				anim.pause()
			elif wanted:
				_notes.append("%s has: %s" % [step.asset, ", ".join(anim.get_animation_list())])
	size = maxf(size, 0.2)
	for i in 3:
		made[i].position.x = (i - 1) * size * 1.35
	var floor_ := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(400, 400)
	floor_.mesh = plane
	var look := StandardMaterial3D.new()
	look.albedo_color = Color(0.42, 0.45, 0.48)
	floor_.material_override = look
	stage.add_child(floor_)
	Game.hud.visible = false
	Game.world.hour = 10.5
	Game.world._light_sky()
	var eye := Camera3D.new()
	stage.add_child(eye)
	eye.fov = 32
	var reach := maxf(size * 2.4, tall * 1.3) / (2.0 * tan(deg_to_rad(eye.fov * 0.5))) + size * 0.5
	eye.position = Vector3(0, tall * 0.62 + reach * 0.22, reach)
	eye.look_at(stage.global_position + Vector3(0, tall * 0.46, 0))
	eye.make_current()
	await _draw(step.name)
	Game.player.camera.make_current()
	Game.hud.visible = true
	stage.queue_free()
