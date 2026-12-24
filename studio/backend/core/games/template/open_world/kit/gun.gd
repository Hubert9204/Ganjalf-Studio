class_name Gun
extends Node3D
## Firearms, seen in first person or in the character's hands. An item of kind "weapon" becomes one with:
##   "gun": {"rate": 8, "auto": true, "magazine": 30, "ammo": "bullets", "reload": 1.7, "spread": 0.7,
##           "recoil": 0.5, "range": 140, "pellets": 1, "zoom": 45, "critical": 2, "falloff": 60,
##           "colour": "#ffd27a", "sound": "shot", "at": [0.13, -0.17, -0.3]}
## Everything has a value of its own when it is left out. It is read again at every shot, so rules may
## change it while the game runs: Game.data.items["rifle"].gun.magazine = 40

var who: Player
var critical := false  ## the shot now being counted hit the head: strike() may read it
var loaded: Dictionary = {}  ## what is left in each weapon's magazine
var aiming := false

var _id := ""
var _shown: Node3D
var _rest_at := Vector3(0.13, -0.17, -0.3)
var _muzzle := Vector3(0, 0, -0.5)
var _high := 0.1  ## its sights: the eye looks just over them when aiming
var _wait := 0.0
var _reload := 0.0
var _heat := 0.0
var _kick := 0.0
var _mark := 0.0
var _mark_head := false
var _sway := Vector2.ZERO
var _step := 0.0
var _flash: OmniLight3D
var _draw: Control
var _fov := 68.0


func _ready() -> void:
	_fov = who.camera.fov
	_flash = OmniLight3D.new()
	_flash.omni_range = 7.0
	_flash.light_energy = 0.0
	add_child(_flash)
	_draw = Control.new()
	_draw.set_anchors_preset(Control.PRESET_FULL_RECT)
	_draw.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_draw.draw.connect(_draw_sight)


func about() -> Dictionary:
	var item: Dictionary = Game.data.get("items", {}).get(_id, {})
	var gun: Variant = item.get("gun", {})
	return gun if gun is Dictionary else {}


## Whether a firearm is in hand.
func held() -> bool:
	return _id != "" and who.weapon == _id


## Called when the player takes a weapon; anything that is not a firearm puts this one away.
func take(id: String) -> void:
	var item: Dictionary = Game.data.get("items", {}).get(id, {})
	if _shown:
		_shown.queue_free()
		_shown = null
	_reload = 0.0
	_id = id if item.has("gun") else ""
	if _id == "":
		return
	if not loaded.has(id):
		loaded[id] = float(Game.flags.get("magazines", {}).get(id, about().get("magazine", 12)))
	_wait = 0.35
	var spot: Array = about().get("at", [0.13, -0.17, -0.3])
	_rest_at = Vector3(spot[0], spot[1], spot[2])
	if not who.first_person or not item.has("model"):
		return
	var scene := Game.world.model(item.model)
	if scene == null:
		return
	_shown = scene.instantiate()
	add_child(_shown)
	_shown.rotation.y = PI  # models look to +z, the eye to -z
	_shown.scale = Vector3.ONE * Game.model_scale(item.model)
	var front := 0.3
	var high := 0.05
	for mesh: MeshInstance3D in _shown.find_children("*", "MeshInstance3D", true, false):
		mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		front = maxf(front, mesh.get_aabb().end.z)
		high = maxf(high, mesh.get_aabb().end.y)
	_muzzle = Vector3(0, high * 0.5, -front)
	_high = high
	position = _rest_at + Vector3(0, -0.35, 0)


func left() -> int:
	return int(loaded.get(_id, 0))


## How many more there are in the bag; -1 when this weapon never runs out.
func spare() -> int:
	return Game.count(about().ammo) if about().has("ammo") else -1


func reload() -> void:
	var most := int(about().get("magazine", 12))
	if _reload > 0.0 or not held() or left() >= most or spare() == 0:
		return
	_reload = float(about().get("reload", 1.7))
	aiming = false
	Sfx.play("reload", global_position)
	who.act(["2H_Ranged_Reload", "1H_Ranged_Reload"], _reload)


## Every physics step with a firearm in hand: ``pressed`` just now, ``down`` still.
func use(pressed: bool, down: bool, aim: bool, delta: float) -> void:
	_wait = maxf(_wait - delta, 0.0)
	_heat = maxf(_heat - delta * 2.6, 0.0)
	aiming = aim and _reload <= 0.0
	if _reload > 0.0:
		_reload -= delta
		if _reload <= 0.0:
			var need := int(about().get("magazine", 12)) - left()
			if about().has("ammo"):
				need = mini(need, Game.count(about().ammo))
				Game.take(about().ammo, need)
			loaded[_id] = left() + need
			_keep()
		return
	if InputMap.has_action("reload") and Input.is_action_just_pressed("reload"):
		reload()
		return
	if _wait > 0.0 or not (pressed or down and about().get("auto", false)):
		return
	if left() <= 0:
		if pressed:
			Sfx.play("empty", global_position)
		reload()
		return
	fire()


func fire() -> void:
	var gun := about()
	_wait = 1.0 / maxf(float(gun.get("rate", 5.0)), 0.1)
	loaded[_id] = left() - 1
	_keep()
	var eye := who.camera
	var wide := float(gun.get("spread", 0.7)) * (0.35 if aiming else 1.0) * (1.0 + _heat * 1.6)
	var from := muzzle()
	var hurts := float(Game.data.items[_id].get("damage", 12))
	var shot: Variant = Game.data.items[_id].get("shot")
	for i in int(gun.get("pellets", 1)):
		var way := -eye.global_basis.z
		way = way.rotated(eye.global_basis.x, deg_to_rad(randfn(0.0, wide * 0.5)))
		way = way.rotated(eye.global_basis.y, deg_to_rad(randfn(0.0, wide * 0.5)))
		if shot is Dictionary:  # rockets, plasma: something that flies
			var seen := _look_for(eye.global_position, eye.global_position + way * 200.0)
			Shot.fire(from, (seen.get("position", eye.global_position + way * 200.0) as Vector3) - from, shot, hurts, true)
		else:
			_hit(eye.global_position, way, from, hurts, gun)
	var kick := float(gun.get("recoil", 0.5))
	who.kick(kick * randf_range(0.8, 1.2) * (0.6 if aiming else 1.0), kick * randf_range(-0.4, 0.4))
	_heat = minf(_heat + 0.25, 1.5)
	_kick = 1.0
	_flash.light_color = Color(String(gun.get("colour", "#ffd27a")))
	_flash.global_position = from
	_flash.light_energy = 3.0
	Sfx.play(String(gun.get("sound", "shot")), global_position)
	if not who.first_person:
		who.act(["2H_Ranged_Shoot", "1H_Ranged_Shoot"], 0.22)


func muzzle() -> Vector3:
	if _shown:
		return global_transform * _muzzle
	return who.hand() + who.facing() * 0.55


func _look_for(from: Vector3, to: Vector3) -> Dictionary:
	return get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, 1 | 4, [who.get_rid()]))


func _hit(eye: Vector3, way: Vector3, from: Vector3, hurts: float, gun: Dictionary) -> void:
	var reach := float(gun.get("range", 140.0))
	# In third person the eye is behind the character: nothing between the two may be hit.
	var start := eye + way * maxf((who.global_position + Vector3(0, 1.5, 0) - eye).dot(way), 0.0)
	var seen := _look_for(start, start + way * reach)
	var end: Vector3 = seen.get("position", start + way * reach)
	_trace(from, end, Color(String(gun.get("colour", "#ffd27a"))))
	if seen.is_empty():
		return
	var foe := seen.collider as Actor
	if foe == null:
		_sparks(end, seen.normal)
		return
	critical = foe.is_head(end)
	var fades := float(gun.get("falloff", 60.0))
	var far := maxf(start.distance_to(end) - fades, 0.0)
	hurts *= randf_range(0.94, 1.06) * (float(gun.get("critical", 2.0)) if critical else 1.0) * clampf(1.0 - far / maxf(fades * 1.5, 1.0), 0.35, 1.0)
	foe.damage(hurts, who.global_position)
	_mark = 0.22
	_mark_head = critical
	critical = false


func _trace(from: Vector3, to: Vector3, colour: Color) -> void:
	var far := from.distance_to(to)
	if far < 1.5:
		return
	var line := MeshInstance3D.new()
	var beam := BoxMesh.new()
	beam.size = Vector3(0.018, 0.018, minf(far, 14.0))
	line.mesh = beam
	line.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var look := StandardMaterial3D.new()
	look.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	look.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	look.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	look.albedo_color = Color(colour, 0.85)
	line.material_override = look
	Game.world.add_child(line)
	var way := (to - from) / far
	line.global_position = from + way * beam.size.z * 0.5
	line.look_at(to, Vector3.UP if absf(way.y) < 0.99 else Vector3.RIGHT)
	var fly := line.create_tween().set_parallel()
	fly.tween_property(line, "global_position", to - way * beam.size.z * 0.5, minf(far / 420.0, 0.09))
	fly.tween_property(look, "albedo_color:a", 0.0, 0.1)
	fly.chain().tween_callback(line.queue_free)


func _sparks(where: Vector3, normal: Vector3) -> void:
	var dust := CPUParticles3D.new()
	dust.one_shot = true
	dust.emitting = true
	dust.explosiveness = 1.0
	dust.amount = 9
	dust.lifetime = 0.4
	dust.direction = normal
	dust.spread = 42.0
	dust.initial_velocity_min = 1.5
	dust.initial_velocity_max = 4.5
	dust.scale_amount_min = 0.5
	var grain := BoxMesh.new()
	grain.size = Vector3.ONE * 0.03
	var look := StandardMaterial3D.new()
	look.albedo_color = Color("c9b79a")
	look.emission_enabled = true
	look.emission = Color("ff9a4a")
	grain.material = look
	dust.mesh = grain
	Game.world.add_child(dust)
	dust.global_position = where + normal * 0.02
	dust.finished.connect(dust.queue_free)


func _keep() -> void:
	Game.flags["magazines"] = loaded


func _process(delta: float) -> void:
	_mark = maxf(_mark - delta, 0.0)
	_kick = move_toward(_kick, 0.0, delta * 9.0)
	_flash.light_energy = move_toward(_flash.light_energy, 0.0, delta * 60.0)
	var here := held() and Game.playing and who.alive
	visible = here
	if _draw.get_parent() == null:  # the interface is made after the player
		if Game.hud == null:
			return
		Game.hud.add_overlay(_draw)
	_draw.visible = here and Game.hud.is_clear()
	_draw.queue_redraw()
	if not held():
		aiming = false
	var eye := who.camera
	var zoom := float(about().get("zoom", _fov * 0.72))
	eye.fov = lerpf(eye.fov, zoom if aiming else _fov, minf(delta * 12.0, 1.0))
	if _shown == null:
		return
	var goal := _rest_at
	if aiming:
		goal = Vector3(0, -_high - 0.02, _rest_at.z + 0.06)
	var speed := Vector2(who.velocity.x, who.velocity.z).length()
	_step += delta * speed * 1.7
	var bob := (0.0016 if aiming else 0.009) * minf(speed / 4.0, 1.4)
	goal += Vector3(sin(_step) * bob, -absf(cos(_step)) * bob, 0)
	goal.z += _kick * 0.05
	var most := float(about().get("reload", 1.7))
	var dip := sin(clampf(_reload / maxf(most, 0.1), 0.0, 1.0) * PI)
	goal += Vector3(-0.03, -0.16, 0.02) * dip
	position = position.lerp(goal, minf(delta * 16.0, 1.0))
	var look := Vector3(_kick * 0.05 - dip * 0.5, 0, dip * 0.45)
	rotation = rotation.lerp(look, minf(delta * 16.0, 1.0))


func _draw_sight() -> void:
	var middle := _draw.size / 2.0
	var ink := Color(1, 1, 1, 0.85)
	if not aiming or _shown == null:
		var gap := 5.0 + (float(about().get("spread", 0.7)) * 5.0) * (1.0 + _heat)
		for way: Vector2 in [Vector2.UP, Vector2.DOWN, Vector2.LEFT, Vector2.RIGHT]:
			_draw.draw_line(middle + way * gap, middle + way * (gap + 8.0), Color(0, 0, 0, 0.5), 4.0)
			_draw.draw_line(middle + way * gap, middle + way * (gap + 8.0), ink, 2.0)
	_draw.draw_circle(middle, 1.6, ink)
	if _mark > 0.0:
		var colour := Color("ffcf4a") if _mark_head else Color.WHITE
		for way: Vector2 in [Vector2(1, 1), Vector2(-1, 1), Vector2(1, -1), Vector2(-1, -1)]:
			_draw.draw_line(middle + way * 8.0, middle + way * (18.0 if _mark_head else 14.0), Color(colour, _mark / 0.22), 3.0 if _mark_head else 2.0)
	var font := ThemeDB.fallback_font
	var at := Vector2(_draw.size.x - 230.0, _draw.size.y - 58.0)
	var words := str(left()) if _reload <= 0.0 else "···"
	var bag := " / %s" % ("∞" if spare() < 0 else str(spare()))
	_draw.draw_string_outline(font, at, words, HORIZONTAL_ALIGNMENT_RIGHT, 90, 46, 8, Color(0, 0, 0, 0.6))
	_draw.draw_string(font, at, words, HORIZONTAL_ALIGNMENT_RIGHT, 90, 46, Color("ff7a5c") if left() <= int(about().get("magazine", 12)) / 5 else ink)
	_draw.draw_string_outline(font, at + Vector2(94, 0), bag, HORIZONTAL_ALIGNMENT_LEFT, 120, 24, 6, Color(0, 0, 0, 0.6))
	_draw.draw_string(font, at + Vector2(94, 0), bag, HORIZONTAL_ALIGNMENT_LEFT, 120, 24, Color(ink, 0.8))
	_draw.draw_string_outline(font, at + Vector2(-60, 26), Game.item_name(_id), HORIZONTAL_ALIGNMENT_RIGHT, 230, 16, 5, Color(0, 0, 0, 0.6))
	_draw.draw_string(font, at + Vector2(-60, 26), Game.item_name(_id), HORIZONTAL_ALIGNMENT_RIGHT, 230, 16, Color(ink, 0.8))
