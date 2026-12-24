class_name Player
extends CharacterBody3D
## The player: moves, swims, fights, uses what is in front. Values come from "player" in game.json.

const GRAVITY := 24.0

var alive := true
var health := 100.0
var most_health := 100.0
var stamina := 100.0
var weapon := ""
var camera: Camera3D
var first_person := false
var locked := false  ## true: the game holds the player still (cutscenes, dialogues)

var _about: Dictionary = {}
var _arm: SpringArm3D
var _look: Node3D
var _anim: AnimationPlayer
var _hold: Array = []
var _yaw := 0.0
var _pitch := -0.22
var _busy := 0.0
var _hit_at := -1.0
var _combo := 0
var _engaged := false  ## striking the target until it falls
var _rest := 0.0
var _safe := 0.0
var _swim := false
var _step := 0.0
var _air := 0.0
var _playing := ""
var _target: Node3D
var target: Actor  ## the creature chosen with Tab, where game.json says "targeting": true
var _ring: MeshInstance3D
var _glow: OmniLight3D
var gun: Gun  ## the firearm in hand, when there is one: gun.held()


func _ready() -> void:
	_about = Game.data.get("player", {})
	most_health = float(_about.get("health", 100))
	health = most_health
	first_person = _about.get("camera", "third") == "first"
	collision_layer = 2
	collision_mask = 1 | 4
	floor_max_angle = deg_to_rad(50)
	floor_snap_length = 0.45
	var body := CollisionShape3D.new()
	var pill := CapsuleShape3D.new()
	pill.radius = 0.4
	pill.height = 1.9
	body.shape = pill
	body.position.y = 0.95
	add_child(body)
	_arm = SpringArm3D.new()
	_arm.shape = SphereShape3D.new()
	(_arm.shape as SphereShape3D).radius = 0.22
	_arm.collision_mask = 1
	_arm.spring_length = 0.0 if first_person else float(_about.get("camera_distance", 5.2))
	_arm.position = Vector3(0, 1.75, 0)
	_arm.top_level = false
	add_child(_arm)
	camera = Camera3D.new()
	camera.fov = float(_about.get("fov", 68))
	camera.near = 0.08
	camera.far = 6000.0
	_arm.add_child(camera)
	camera.make_current()
	gun = Gun.new()
	gun.who = self
	camera.add_child(gun)
	set_model(_about.get("model", "adventurers/Knight"), _about.get("hold", []))


## Changes the character the player sees. ``hold``: the meshes shown in the hands.
func set_model(asset: String, hold: Array) -> void:
	if _look:
		_look.queue_free()
	_hold = hold
	_look = Actor.dress(asset, hold, _about.get("tint", ""))
	if _look == null:
		return
	_look.scale = Vector3.ONE * float(_about.get("scale", 1.0)) * Game.model_scale(asset)
	_look.visible = not first_person
	_look.rotation.y = _yaw + PI
	add_child(_look)
	_anim = _look.find_child("AnimationPlayer", true, false)
	if _anim:
		for called: String in ["Idle", "Walking_A", "Running_A", "Jump_Idle", "Blocking", "Walking_Backwards", "Walk", "Run"]:
			if _anim.has_animation(called):
				_anim.get_animation(called).loop_mode = Animation.LOOP_LINEAR


## Puts a weapon of game.json in the player's hands.
func wield(id: String) -> void:
	var about: Dictionary = Game.data.get("items", {}).get(id, {})
	if about.is_empty() or Game.count(id) == 0:
		return
	weapon = id
	var hold: Array = about.get("hold", _hold)
	if _look:
		for slot: Node in _look.find_children("handslot*", "", true, false):
			for held: Node in slot.get_children():
				if held is Node3D:
					held.visible = held.name in hold
	gun.take(id)
	Game.item_changed.emit(id, Game.count(id))


## Where the right hand is.
func hand() -> Vector3:
	var slot := _look.find_child("handslot*r", true, false) as Node3D if _look else null
	return slot.global_position if slot else global_position + Vector3(0, 1.4, 0) + camera.global_basis.x * 0.25


func facing() -> Vector3:
	return Vector3(-sin(_yaw), 0, -cos(_yaw))


## A movement of the arms, by the first name the character has.
func act(names: Array, seconds: float) -> void:
	if _anim and not first_person:
		_show(names, 1.0, 0.08, true)
		_busy = maxf(_busy, seconds)


## The view jumps up a little: degrees.
func kick(up: float, side := 0.0) -> void:
	_pitch = clampf(_pitch + deg_to_rad(up), -1.35, 1.1)
	_yaw += deg_to_rad(side)


## The next weapon in the bag, or the one before.
func next_weapon(step := 1) -> void:
	var all: Array = Game.items.keys().filter(func(id: String) -> bool:
		return Game.data.get("items", {}).get(id, {}).get("kind", "") == "weapon")
	if all.size() > 1:
		wield(all[posmod(all.find(weapon) + step, all.size())])
		Sfx.play("draw")


func _show(names: Array, speed := 1.0, blend := 0.16, again := false) -> float:
	if _anim == null:
		return 0.5
	for called: String in names:
		if _anim.has_animation(called):
			if again or _playing != called or not _anim.is_playing():
				if again:
					_anim.stop(true)
				_anim.play(called, blend, speed)
				_playing = called
			_anim.speed_scale = 1.0
			return _anim.get_animation(called).length / absf(speed)
	return 0.5


func _unhandled_input(event: InputEvent) -> void:
	if not Game.playing or locked:
		return
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		var speed := 0.0024 * float(Game.settings.mouse)
		_yaw -= event.relative.x * speed
		_pitch = clampf(_pitch - event.relative.y * speed, -1.35, 1.1)
	elif event is InputEventMouseButton and event.pressed and not first_person:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			_arm.spring_length = maxf(_arm.spring_length - 0.5, 2.2)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_arm.spring_length = minf(_arm.spring_length + 0.5, 9.0)
	elif event is InputEventMouseButton and event.pressed and event.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
		next_weapon(-1 if event.button_index == MOUSE_BUTTON_WHEEL_UP else 1)


## Turns the view: yaw and pitch in degrees.
func look(yaw: float, pitch := -12.0) -> void:
	_yaw = deg_to_rad(yaw)
	_pitch = deg_to_rad(pitch)
	if _look:
		_look.rotation.y = _yaw + PI


func _process(delta: float) -> void:
	var stick := Vector2(Input.get_joy_axis(0, JOY_AXIS_RIGHT_X), Input.get_joy_axis(0, JOY_AXIS_RIGHT_Y))
	if stick.length() > 0.2 and Game.playing and not locked:
		_yaw -= stick.x * delta * 2.6
		_pitch = clampf(_pitch - stick.y * delta * 1.9, -1.35, 1.1)
	_arm.global_rotation = Vector3(_pitch, _yaw, 0)
	if first_person:
		_arm.position = Vector3(0, 1.72, 0)
	elif gun.held():  # over the right shoulder, nearer when aiming
		_arm.position = _arm.position.lerp(Vector3(0, 1.75, 0) + Basis(Vector3.UP, _yaw).x * (0.62 if gun.aiming else 0.45), delta * 9.0)


func _physics_process(delta: float) -> void:
	_busy = maxf(_busy - delta, 0.0)
	_safe = maxf(_safe - delta, 0.0)
	_rest = maxf(_rest - delta, 0.0)
	var free := Game.playing and alive and not locked
	var stick := Input.get_vector("left", "right", "forward", "back") if free else Vector2.ZERO
	var way := Vector3(stick.x, 0, stick.y).rotated(Vector3.UP, _yaw)
	var aimed := target != null and is_instance_valid(target) and target.alive
	var armed := gun.held()
	if free and _engaged and not aimed and not armed:
		target = _attacker()  # the next of those who are upon the player
		aimed = target != null
	if free and aimed and not armed and Input.is_action_just_pressed("attack"):
		_engaged = true
	elif armed or not free or not aimed or stick != Vector2.ZERO or Input.is_action_just_pressed("dodge") or Input.is_action_just_pressed("jump"):
		_engaged = false
	var gap := 0.0
	if _engaged:  # walks up to its target by itself, then keeps striking
		var to := target.global_position - global_position
		gap = Vector2(to.x, to.z).length() - _range(target)
		if gap > 0.0:
			way = Actor.around(self, target.global_position, 1.0)
	var blocking := free and Input.is_action_pressed("block") and _busy <= 0.0 and not armed
	if armed and free and not _swim and not _playing.begins_with("Dodge"):
		gun.use(Input.is_action_just_pressed("attack"), Input.is_action_pressed("attack"), Input.is_action_pressed("block"), delta)
	var running := free and Input.is_action_pressed("run") and stick != Vector2.ZERO and stamina > 1.0 and not blocking
	running = running or gap > 4.0 and stamina > 25.0
	var speed := float(_about.get("speed", 4.2)) * (1.75 if running else 1.0) * (0.45 if blocking else 0.6 if gun.aiming else 1.0)
	var land := Game.world.ground(global_position.x, global_position.z)
	if Game.world.inside(global_position):
		land = float(Game.world.place_at(global_position).get("inside", {}).get("y", 0.0))
	_swim = land < -1.25 and global_position.y < -0.9
	if _swim:
		velocity.y = move_toward(velocity.y, (-1.25 - global_position.y) * 3.0, delta * 20.0)
		speed *= 0.62
	else:
		velocity.y -= GRAVITY * delta
	stamina = clampf(stamina + delta * (-13.0 if running else (16.0 if _rest <= 0.0 else 0.0)), 0.0, 100.0)
	if free and _busy <= 0.0:
		if Input.is_action_just_pressed("jump") and (is_on_floor() or _air < 0.12) and not _swim:
			velocity.y = float(_about.get("jump", 8.4))
			_air = 1.0
			Sfx.play("jump", global_position)
		elif Input.is_action_just_pressed("dodge") and stamina > 18.0 and is_on_floor():
			_dodge(way)
		elif _engaged:
			if gap <= 0.0 and not _swim:
				_attack()
		elif not armed and not aimed and Input.is_action_pressed("attack") and not _swim and stamina > 6.0:
			_attack()
	_air = 0.0 if is_on_floor() else _air + delta
	if _hit_at >= 0.0:
		_hit_at -= delta
		if _hit_at < 0.0:
			_strike()
	var grip := 45.0 if is_on_floor() else 14.0
	if _busy > 0.0 and _playing.begins_with("Dodge"):
		grip = 4.0
	elif _busy > 0.0 and not armed:
		way *= 0.25
	velocity.x = move_toward(velocity.x, way.x * speed, delta * grip)
	velocity.z = move_toward(velocity.z, way.z * speed, delta * grip)
	move_and_slide()
	if global_position.y < land - 1.0:
		global_position.y = land + 0.2
		velocity.y = 0.0
	var edge := Game.world.half * 1.15
	global_position.x = clampf(global_position.x, -edge, edge)
	global_position.z = clampf(global_position.z, -edge, edge)
	_animate(way, running, blocking, delta)
	_find_target()
	_follow_target()
	if free and _target and Input.is_action_just_pressed("use"):
		_target.use()


func _animate(way: Vector3, running: bool, blocking: bool, delta: float) -> void:
	if _look == null:
		return
	var flat := Vector2(velocity.x, velocity.z).length()
	if way.length() > 0.1 and _busy <= 0.0:
		_look.rotation.y = lerp_angle(_look.rotation.y, atan2(way.x, way.z), delta * 12.0)
	if gun.held() and (gun.aiming or _busy > 0.0):
		_look.rotation.y = lerp_angle(_look.rotation.y, _yaw + PI, delta * 18.0)
	if not alive or _busy > 0.0:
		return
	if _swim:
		_show(["Walking_C", "Walking_A", "Walk"], 0.7)
	elif not is_on_floor() and _air > 0.12:
		_show(["Jump_Idle", "Idle"])
	elif blocking:
		_look.rotation.y = lerp_angle(_look.rotation.y, _yaw + PI, delta * 12.0)
		_show(["Blocking", "Idle"])
	elif flat > 0.4:
		if running:
			_show(["Running_A", "Run"], clampf(flat / 6.4, 0.6, 1.5))
		else:
			_show(["Running_B", "Walking_A", "Walk"], clampf(flat / 4.6, 0.6, 1.4))
		_step += delta * flat
		if _step > (2.3 if running else 1.7):
			_step = 0.0
			Sfx.play("splash" if global_position.y < 0.15 else "step_run" if running else "step_walk", global_position)
	elif gun.aiming:
		_show(["2H_Ranged_Aiming", "1H_Ranged_Aiming", "Idle"])
	else:
		_show(["Idle", "Unarmed_Idle"])


func _dodge(way: Vector3) -> void:
	stamina -= 18.0
	_rest = 0.6
	if way.length() < 0.1:
		way = -Vector3(sin(_look.rotation.y), 0, cos(_look.rotation.y))
		_busy = _show(["Dodge_Backward"], 1.5, 0.05, true)
	else:
		_look.rotation.y = atan2(way.x, way.z)
		_busy = _show(["Dodge_Forward"], 1.5, 0.05, true)
	_busy = minf(_busy, 0.42)
	_safe = 0.35
	velocity.x = way.x * 11.0
	velocity.z = way.z * 11.0
	Sfx.play("whoosh", global_position)


func _attack() -> void:
	var about: Dictionary = Game.data.get("items", {}).get(weapon, {})
	var moves: Array = about.get("attacks", ["1H_Melee_Attack_Slice_Diagonal", "1H_Melee_Attack_Slice_Horizontal", "1H_Melee_Attack_Chop"] if weapon else ["Unarmed_Melee_Attack_Punch_A", "Unarmed_Melee_Attack_Punch_B", "Unarmed_Melee_Attack_Kick"])
	var speed := float(about.get("speed", 1.35))
	_look.rotation.y = _yaw + PI
	if target and is_instance_valid(target):
		var to := target.global_position - global_position
		_look.rotation.y = atan2(to.x, to.z)
	_busy = _show([moves[_combo % moves.size()]], speed, 0.08, true) * 0.72
	_hit_at = _busy * 0.42
	_combo += 1
	if not _engaged:
		stamina -= 7.0
	_rest = 0.7
	Sfx.play("whoosh", global_position)


## How close the player must be to hit someone with what is in hand.
func _range(foe: Actor) -> float:
	var about: Dictionary = Game.data.get("items", {}).get(weapon, {})
	if about.has("shot"):
		return 20.0
	return float(about.get("reach", 2.5 if weapon else 1.7)) * 0.8 + foe.girth - 0.42


func _attacker() -> Actor:
	var best: Actor = null
	for foe: Actor in get_tree().get_nodes_in_group("creatures"):
		var away := foe.global_position.distance_to(global_position)
		if foe.is_hunting() and away < 7.0 and (best == null or away < best.global_position.distance_to(global_position)):
			best = foe
	return best


## Chooses the next creature in sight, nearest to the middle of the view first.
func next_target() -> void:
	var near: Array = get_tree().get_nodes_in_group("creatures").filter(func(a: Actor) -> bool:
		return a.alive and a.global_position.distance_to(global_position) < 45.0 and not camera.is_position_behind(a.global_position))
	if near.is_empty():
		target = null
		return
	near.sort_custom(func(a: Actor, b: Actor) -> bool: return a.global_position.distance_to(global_position) < b.global_position.distance_to(global_position))
	target = near[(near.find(target) + 1) % near.size()]
	Sfx.play("click")


func _follow_target() -> void:
	if Game.playing and InputMap.has_action("target") and Input.is_action_just_pressed("target"):
		next_target()
	if target and (not is_instance_valid(target) or not target.alive or target.global_position.distance_to(global_position) > 60.0):
		target = null
	if _ring == null:
		if target == null:
			return
		_ring = MeshInstance3D.new()
		var hoop := TorusMesh.new()
		hoop.inner_radius = 0.72
		hoop.outer_radius = 0.82
		_ring.mesh = hoop
		var look_ := StandardMaterial3D.new()
		look_.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		look_.albedo_color = Color(1.0, 0.36, 0.25)
		_ring.material_override = look_
		_ring.top_level = true
		add_child(_ring)
	_ring.visible = target != null
	if target:
		_ring.scale = Vector3.ONE * maxf(1.0, target.girth / 0.6)
		_ring.global_position = target.global_position + Vector3(0, 0.08, 0)


## Makes what the player holds shine: glow(Color("4aa3ff"), 2.0). Strength 0 puts it out.
func glow(colour: Color, strength := 1.5) -> void:
	if _look == null:
		return
	for slot: Node in _look.find_children("handslot*", "", true, false):
		for held: Node in slot.find_children("*", "MeshInstance3D", true, false):
			var mesh := held as MeshInstance3D
			for i in mesh.mesh.get_surface_count():
				var was := mesh.mesh.surface_get_material(i) as BaseMaterial3D
				if was == null or strength <= 0.0:
					mesh.set_surface_override_material(i, null)
					continue
				var now := was.duplicate() as BaseMaterial3D
				now.emission_enabled = true
				now.emission = colour
				now.emission_energy_multiplier = strength
				mesh.set_surface_override_material(i, now)
	if _glow == null:
		_glow = OmniLight3D.new()
		_glow.omni_range = 4.0
		_glow.position = Vector3(0.4, 1.0, 0.4)
		add_child(_glow)
	_glow.light_color = colour
	_glow.light_energy = strength * 0.6


func _strike() -> void:
	var about: Dictionary = Game.data.get("items", {}).get(weapon, {})
	if about.has("shot"):
		var from := global_position + Vector3(0, 1.35, 0)
		var far := camera.global_position - camera.global_basis.z * 60.0
		if target and is_instance_valid(target):
			Shot.fire(from, target.global_position + Vector3(0, 0.9, 0) - from, about.shot, float(about.get("damage", 10)), true)
			return
		var seen := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(camera.global_position, far, 5, [get_rid()]))
		Shot.fire(from, (seen.get("position", far) as Vector3) - from, about.shot, float(about.get("damage", 10)), true)
		return
	var reach := float(about.get("reach", 2.5 if weapon else 1.7))
	var facing := Vector3(sin(_look.rotation.y), 0, cos(_look.rotation.y))
	for foe: Actor in get_tree().get_nodes_in_group("creatures"):
		if target and is_instance_valid(target) and foe != target:
			continue  # with a target only the target is struck, never who stands near
		var way := foe.global_position - global_position
		if way.length() < reach + 0.08 + foe.girth and absf(way.y) < 2.5 and Vector3(way.x, 0, way.z).normalized().dot(facing) > 0.25:
			foe.damage(float(about.get("damage", 6)) * randf_range(0.85, 1.15), global_position)


## The nearest thing in front that can be used: people, items, chests, anything in group "usable"
## with the functions prompt() and use().
func _find_target() -> void:
	_target = null
	var best := 3.0
	if Game.playing and alive and not locked:
		var facing := -camera.global_basis.z
		for node: Node in get_tree().get_nodes_in_group("usable"):
			var one := node as Node3D
			if one == null:
				continue
			var way := one.global_position + Vector3(0, 0.6, 0) - global_position - Vector3(0, 0.9, 0)
			var far := way.length() - (0.6 if way.normalized().dot(facing) > 0.5 else 0.0)
			if far < best and one.prompt() != "":
				best = far
				_target = one
	Game.hud.prompt(_target.prompt() if _target else "")


func heal(amount: float) -> void:
	health = minf(health + amount, most_health)


## game/game.gd may change the amount first (armour, a shield): func hurt(amount: float, from: Vector3) -> float
func damage(amount: float, from := Vector3.INF) -> void:
	if not alive or _safe > 0.0 or not Game.playing:
		return
	if from != Vector3.INF and Input.is_action_pressed("block") and not gun.held():
		var way := (from - global_position).normalized()
		if way.dot(Vector3(sin(_look.rotation.y), 0, cos(_look.rotation.y))) > 0.2 and stamina > 8.0:
			stamina -= 14.0
			_rest = 0.8
			_show(["Block_Hit"], 1.3, 0.05, true)
			_busy = 0.2
			Sfx.play("clang", global_position)
			return
	var said: Variant = Game.call_rule("hurt", [amount, from])
	if said is float or said is int:
		amount = float(said)
	if amount <= 0.0:
		return
	health -= amount
	_safe = 0.35
	Game.hurt.emit(amount)
	Sfx.play("hurt", global_position)
	if health <= 0.0:
		_die()
	elif _busy <= 0.0:
		_busy = minf(_show(["Hit_A"], 1.6, 0.05, true), 0.3)


func _die() -> void:
	alive = false
	health = 0.0
	_show(["Death_A", "Death"], 1.0, 0.1, true)
	Game.call_rule("player_died")
	Game.when(2.2, func() -> void: Game.hud.show_death())


## Back to life at the last place discovered, or where the game began.
func revive() -> void:
	var spot := Vector3(Game.world.layout.spawn[0], Game.world.layout.spawn[1], Game.world.layout.spawn[2])
	var best := INF
	for called: String in Game.seen:
		var place := Game.world.place(called)
		if place and place.kind in ["village", "camp", "castle"]:
			var away := Vector2(place.x - global_position.x, place.z - global_position.z).length()
			if away < best:
				best = away
				spot = Game.world.free_spot(Vector3(place.x, place.y, place.z), place.radius * 0.4, 3.0)
	alive = true
	health = most_health
	stamina = 100.0
	_busy = 0.0
	velocity = Vector3.ZERO
	global_position = spot + Vector3(0, 0.3, 0)
	Game.world.stream(true)
