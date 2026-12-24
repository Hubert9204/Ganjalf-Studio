class_name Actor
extends CharacterBody3D
## Anyone who is not the player: people who talk, creatures that hunt, animals that run away.
## Built from an entry of "characters" or "creatures" in game.json.

const NAMES := {
	"idle": ["Idle", "Unarmed_Idle", "2H_Melee_Idle"],
	"walk": ["Walking_A", "Walk", "Walking_B"],
	"run": ["Running_A", "Run", "Running_B", "Walking_A"],
	"attack": ["1H_Melee_Attack_Slice_Diagonal", "1H_Melee_Attack_Chop", "Attack", "Unarmed_Melee_Attack_Punch_A"],
	"hit": ["Hit_A", "Hit_B"],
	"death": ["Death_A", "Death", "Death_B"],
}
const LOOPS := ["idle", "walk", "run"]

var id := ""
var about: Dictionary = {}
var behaviour := "person"  ## person, hostile, neutral (fights back), shy, calm, friend (stays with the player)
var alive := true
var health := 40.0
var most_health := 40.0
var home := Vector3.ZERO

var _look: Node3D
var _anim: AnimationPlayer
var _names: Dictionary = {}
var _state := "idle"
var _timer := 0.0
var _goal := Vector3.ZERO
var _busy := 0.0
var _struck := false
var _angry := false
var _bar: Node3D
var girth := 0.42  ## how far its body reaches from the middle
var _tall := 1.8
var _tag: Label3D
var _held := 0.0
var _wakes := false


func setup(new_id: String, entry: Dictionary, how: String) -> void:
	id = new_id
	about = entry
	behaviour = how
	most_health = float(entry.get("health", 40))
	health = most_health


func _ready() -> void:
	collision_layer = 4
	collision_mask = 1 | 2 | 4
	floor_max_angle = deg_to_rad(52)
	floor_snap_length = 0.5
	var size := float(about.get("scale", 1.0))
	_look = Actor.dress(about.get("model", "adventurers/Rogue"), about.get("hold", []), about.get("tint", ""))
	if _look:
		_look.scale = Vector3.ONE * size * Game.model_scale(about.get("model", ""))
		add_child(_look)
		_anim = _look.find_child("AnimationPlayer", true, false)
		_names = Actor.match_names(_anim, about.get("animations", {}))
		for mesh: MeshInstance3D in _look.find_children("*", "MeshInstance3D", true, false):
			_tall = maxf(_tall, mesh.get_aabb().end.y * _look.scale.y)
			mesh.visibility_range_end = 150.0
	var body := CollisionShape3D.new()
	var pill := CapsuleShape3D.new()
	girth = float(about.get("radius", 1.35 if String(about.get("model", "")).begins_with("dragon") else 0.42)) * size
	pill.radius = girth
	pill.height = maxf(minf(_tall, 2.0), pill.radius * 2.0 + 0.05)
	body.shape = pill
	body.position.y = pill.height * 0.5
	add_child(body)
	if behaviour == "person":
		add_to_group("usable")
		_name_tag()
	elif behaviour == "friend":
		# In nobody's way, and nobody's target.
		add_to_group("friends")
		collision_layer = 0
		collision_mask = 1
	else:
		add_to_group("creatures")
		if about.has("level"):
			set_tag("%s  Lv %d" % [about.get("name", id.capitalize()), int(about.level)])
	_play("idle")
	_timer = randf_range(1.0, 5.0)


## A character model with only the named things in its hands. KayKit characters carry every weapon
## they own as separate meshes ("1H_Sword", "Badge_Shield", "2H_Staff", "Mug"...).
static func dress(asset: String, hold: Array, tint := "") -> Node3D:
	var scene: PackedScene = Game.world.model(asset)
	if scene == null:
		return null
	var node: Node3D = scene.instantiate()
	arm(node, asset, hold)
	if tint:
		for mesh: MeshInstance3D in node.find_children("*", "MeshInstance3D", true, false):
			for i in mesh.mesh.get_surface_count():
				var was := mesh.get_active_material(i) as BaseMaterial3D
				if was:
					var now := was.duplicate() as BaseMaterial3D
					now.albedo_color = Color(tint)
					mesh.set_surface_override_material(i, now)
	return node


## Shows in the hands only what is in ``hold``: a mesh the character carries, by its name, or a model of
## the library ("adventurers/sword_1handed"), the first in the right hand and the next in the left.
static func arm(node: Node3D, asset: String, hold: Array) -> void:
	for slot: Node in node.find_children("handslot*", "", true, false):
		for held: Node in slot.get_children():
			if held.has_meta(&"given"):
				slot.remove_child(held)
				held.queue_free()
			elif held is Node3D:
				held.visible = held.name in hold
	var side := "r"
	for name: String in hold:
		if "/" not in name:
			continue
		var slot := node.find_child("handslot*" + side, true, false) as Node3D
		var scene: PackedScene = Game.world.model(name)
		if slot == null or scene == null:
			continue
		var thing: Node3D = scene.instantiate()
		thing.set_meta(&"given", true)
		thing.scale *= Game.model_scale(name) / Game.model_scale(asset)
		slot.add_child(thing)
		side = "l"


static func match_names(anim: AnimationPlayer, own: Dictionary) -> Dictionary:
	var found := {}
	if anim == null:
		return found
	for wanted: String in NAMES:
		for candidate: String in [own.get(wanted, "")] + NAMES[wanted]:
			if candidate and anim.has_animation(candidate):
				found[wanted] = candidate
				if wanted in LOOPS:
					anim.get_animation(candidate).loop_mode = Animation.LOOP_LINEAR
				break
	return found


func _play(what: String, speed := 1.0, again := false) -> float:
	var called: String = _names.get(what, "")
	if called == "":
		return 0.4
	if again or _anim.current_animation != called:
		if again:
			_anim.stop(true)
		_anim.play(called, 0.18, speed)
	return _anim.get_animation(called).length / speed


## Words over the head: a level, a rank, the colour of an outlaw. Call it again to change them.
func set_tag(words: String, colour := Color(1, 0.95, 0.82)) -> void:
	if _tag == null:
		_name_tag()
	_tag.text = words
	_tag.modulate = colour


## Cannot move or attack for some seconds: stun, root, sleep (``wakes``: the first blow ends it).
func hold(seconds: float, wakes := false) -> void:
	_held = maxf(_held, seconds)
	_wakes = wakes


func _name_tag() -> void:
	var tag := Label3D.new()
	_tag = tag
	tag.text = about.get("name", id.capitalize())
	tag.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	tag.font_size = 40
	tag.fixed_size = true  # as large from near as from far
	tag.pixel_size = 0.00075
	tag.outline_size = 10
	tag.position.y = _tall + 0.62
	tag.modulate = Color(1, 0.95, 0.82)
	tag.visibility_range_end = 18.0
	add_child(tag)


func is_hunting() -> bool:
	return alive and _state in ["chase", "attack"]


func prompt() -> String:
	return Game.text("talk") % about.get("name", id.capitalize())


func use() -> void:
	_face(Game.player.global_position, 1.0)
	_play("idle")
	_state = "idle"
	_timer = 6.0
	Game.talk(id)


func _physics_process(delta: float) -> void:
	if not alive or Game.player == null:
		return
	if behaviour == "friend":
		_accompany(delta)
		return
	var here := global_position
	var foe := Game.player.global_position
	var away := here.distance_to(foe)
	if away > 95.0:
		return
	_busy = maxf(_busy - delta, 0.0)
	_timer -= delta
	_held = maxf(_held - delta, 0.0)
	var speed := float(about.get("speed", 3.0))
	var wish := Vector3.ZERO
	var pace := 0.0
	if _held > 0.0:
		_state = "idle"
		_play("idle", 0.3)
	elif _busy > 0.0:
		if _state == "attack" and not _struck and _busy < float(about.get("windup", 0.45)):
			_struck = true
			if about.has("shot") and away > _bite():
				var mouth := here + Vector3(0, _tall * 0.6, 0)
				Shot.fire(mouth, foe + Vector3(0, 1.0, 0) - mouth, about.shot, float(about.get("damage", 8)), false)
			elif away < (_bite() if about.has("shot") else _reach()) + 0.5 and Game.player.alive:
				Game.player.damage(float(about.get("damage", 8)), here)
	elif Game.playing:
		var sight := float(about.get("sight", 20.0)) * (0.6 if Game.world.is_night() and behaviour == "shy" else 1.0)
		var hunting: bool = (behaviour == "hostile" or _angry) and Game.player.alive and away < sight * (1.6 if _state == "chase" else 1.0) and here.distance_to(home) < 60.0
		if hunting:
			if _state != "chase" and _state != "attack":
				Sfx.play("growl", here)
			_state = "chase"
			_face(foe, delta * 7.0)
			if away < _reach():
				if _timer <= 0.0:
					_state = "attack"
					_struck = false
					_busy = _play("attack", float(about.get("attack_speed", 1.0)), true)
					_timer = _busy + float(about.get("rest", 0.9))
				else:
					_play("idle")
			else:
				wish = _way(foe)
				pace = speed
		elif behaviour == "shy" and away < sight * 0.7:
			_state = "flee"
			wish = _way(here + (here - foe).normalized() * 10.0)
			pace = speed * 1.9
		elif _timer <= 0.0:
			_timer = randf_range(2.5, 7.0)
			var roam := float(about.get("roam", 5.0 if behaviour == "person" else 14.0))
			if roam > 0.0 and randf() < 0.65:
				_state = "walk"
				_goal = Game.world.free_spot(home, roam)
			else:
				_state = "idle"
		if _state == "walk":
			if Vector2(_goal.x - here.x, _goal.z - here.z).length() < 0.7:
				_state = "idle"
			else:
				wish = _way(_goal)
				pace = minf(speed, 1.7)
		if wish != Vector3.ZERO and not Game.world.inside(here) and Game.world.ground(here.x + wish.x * 1.5, here.z + wish.z * 1.5) < -0.4:
			wish = Vector3.ZERO
			_state = "idle"
		if wish != Vector3.ZERO:
			_face(here + wish, delta * 8.0)
			_play("run" if pace > 2.3 else "walk", clampf(pace / (4.2 if pace > 2.3 else 1.6), 0.7, 1.7))
		elif _state in ["idle", "walk"]:
			_play("idle")
	velocity.x = move_toward(velocity.x, wish.x * pace, delta * 18.0)
	velocity.z = move_toward(velocity.z, wish.z * pace, delta * 18.0)
	velocity.y -= 22.0 * delta
	move_and_slide()
	var floor_ := Game.world.ground(global_position.x, global_position.z)
	if Game.world.inside(home):
		floor_ = home.y - 0.2
	if global_position.y < floor_ - 0.6:
		global_position.y = floor_ + 0.1
		velocity.y = 0.0


## Keeps by the player, warns of enemies that are near, and fights them if it has "damage".
func _accompany(delta: float) -> void:
	var here := global_position
	var leader := Game.player.global_position
	var away := here.distance_to(leader)
	_busy = maxf(_busy - delta, 0.0)
	_timer -= delta
	_held -= delta
	if away > 40.0 or Game.world.inside(here) != Game.world.inside(leader):
		global_position = leader + Vector3(1.2, 0.3, 1.2) if Game.world.inside(leader) else Game.world.free_spot(leader, 4.0, 1.5) + Vector3(0, 0.3, 0)
		velocity = Vector3.ZERO
		return
	var speed := float(about.get("speed", 5.0))
	var wish := Vector3.ZERO
	var pace := 0.0
	var foe := _nearest_foe(leader, float(about.get("sight", 14.0))) if Game.playing else null
	if foe and _held <= 0.0:
		_held = 5.0
		Sfx.play(about.get("voice", "bark"), here)
		Game.call_rule("warned", [self, foe])
	var strikes := foe != null and float(about.get("damage", 0.0)) > 0.0
	if _busy > 0.0:
		if _state == "attack" and not _struck and _busy < float(about.get("windup", 0.45)):
			_struck = true
			if foe and here.distance_to(foe.global_position) < _reach() + foe.girth + 0.6:
				foe.damage(float(about.damage), here)
	elif strikes and here.distance_to(foe.global_position) < _reach() + foe.girth:
		_face(foe.global_position, delta * 7.0)
		if _timer <= 0.0:
			_state = "attack"
			_struck = false
			_busy = _play("attack", float(about.get("attack_speed", 1.0)), true)
			_timer = _busy + float(about.get("rest", 0.9))
		else:
			_play("idle")
	else:
		var goal := foe.global_position if strikes else leader
		if strikes or away > (2.2 if _state == "walk" else 3.4):
			_state = "walk"
			wish = _way(goal)
			pace = speed * clampf(away / 6.0, 0.45, 1.8) if not strikes else speed
			_face(here + wish, delta * 8.0)
			_play("run" if pace > 2.3 else "walk", clampf(pace / (4.2 if pace > 2.3 else 1.6), 0.7, 1.7))
		else:
			_state = "idle"
			_play("idle")
			if foe:
				_face(foe.global_position, delta * 5.0)
	velocity.x = move_toward(velocity.x, wish.x * pace, delta * 18.0)
	velocity.z = move_toward(velocity.z, wish.z * pace, delta * 18.0)
	velocity.y -= 22.0 * delta
	move_and_slide()
	var floor_ := Game.world.ground(global_position.x, global_position.z)
	if not Game.world.inside(here) and global_position.y < floor_ - 0.6:
		global_position.y = floor_ + 0.1
		velocity.y = 0.0


func _nearest_foe(from: Vector3, sight: float) -> Actor:
	var best: Actor = null
	for one: Actor in get_tree().get_nodes_in_group("creatures"):
		if one.alive and (one.behaviour == "hostile" or one._angry) and one.global_position.distance_to(from) < sight:
			sight = one.global_position.distance_to(from)
			best = one
	return best


## Who shoots also strikes what stands right in front.
func _bite() -> float:
	return girth + 1.6


func _reach() -> float:
	if about.has("shot"):
		return float(about.get("reach", 13.0))
	return maxf(float(about.get("reach", 1.7)) * float(about.get("scale", 1.0)), girth + 0.9)


## The way to a goal, bent around whatever stands in front.
func _way(goal: Vector3) -> Vector3:
	return Actor.around(self, goal, 1.0 if get_instance_id() % 2 else -1.0)


static func around(who: Node3D, goal: Vector3, side: float) -> Vector3:
	var straight := Vector3(goal.x - who.global_position.x, 0, goal.z - who.global_position.z).normalized()
	var space := who.get_world_3d().direct_space_state
	var from := who.global_position + Vector3(0, 0.8, 0)
	for turn: float in [0.0, 0.6, -0.6, 1.2, -1.2, 1.9, -1.9]:
		var way := straight.rotated(Vector3.UP, turn * side)
		var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(from, from + way * 1.9, 1))
		if hit.is_empty() or hit.normal.y > 0.65:
			return way
	return -straight


func _face(where: Vector3, amount: float) -> void:
	var way := where - global_position
	if Vector2(way.x, way.z).length() > 0.05:
		rotation.y = lerp_angle(rotation.y, atan2(way.x, way.z), clampf(amount, 0.0, 1.0))


## Takes damage; ``from`` pushes it back. Creatures that were calm get angry.
## game/game.gd may change the amount first: func strike(amount: float, foe: Actor) -> float
## Whether a point where a shot landed is on the head.
func is_head(point: Vector3) -> bool:
	var bones := _look.find_child("Skeleton3D", true, false) as Skeleton3D if _look else null
	var head := -1
	if bones:
		head = maxi(bones.find_bone("head"), bones.find_bone("Head"))
	if head < 0:
		return false
	var at := bones.global_transform * bones.get_bone_global_pose(head).origin
	var upright := at.y - global_position.y > girth * 1.9
	return point.y > at.y - 0.02 if upright else point.distance_to(at) < girth * 0.9


func damage(amount: float, from: Vector3) -> void:
	if not alive or behaviour in ["person", "friend"]:
		return
	var said: Variant = Game.call_rule("strike", [amount, self])
	if said is float or said is int:
		amount = float(said)
	if amount <= 0.0:
		Game.hud.number(global_position + Vector3(0, _tall + 0.2, 0), "0")
		return
	health -= amount
	_held = 0.0 if _wakes else _held
	_angry = behaviour in ["hostile", "neutral"]
	var push := (global_position - from).normalized()
	velocity += Vector3(push.x, 0.25, push.z) * 5.0
	Game.hud.number(global_position + Vector3(0, _tall + 0.2, 0), str(roundi(amount)))
	Sfx.play("hit", global_position)
	if health <= 0.0:
		_die()
	elif _state != "attack" or randf() < 0.5:
		_state = "hit"
		_busy = minf(_play("hit", 1.4, true), 0.45)
	_show_bar()


func _show_bar() -> void:
	if _bar == null:
		_bar = Node3D.new()
		_bar.position.y = _tall + 0.3
		for part: Array in [[Color(0, 0, 0, 0.6), 1.04, 0.12, 0], [Color(0.85, 0.2, 0.15), 1.0, 0.08, 1]]:
			var strip := Sprite3D.new()
			var dot := GradientTexture2D.new()
			dot.width = 100
			dot.height = 10
			dot.gradient = Gradient.new()
			dot.gradient.colors = PackedColorArray([Color.WHITE, Color.WHITE])
			strip.texture = dot
			strip.modulate = part[0]
			strip.pixel_size = 0.01 * float(part[1])
			strip.scale.y = float(part[2]) * 10.0
			strip.billboard = BaseMaterial3D.BILLBOARD_ENABLED
			strip.render_priority = part[3]
			strip.no_depth_test = true
			strip.name = "fill" if part[3] else "back"
			_bar.add_child(strip)
		add_child(_bar)
	var fill: Sprite3D = _bar.get_node("fill")
	fill.region_enabled = true
	fill.region_rect = Rect2(0, 0, 100.0 * clampf(health / most_health, 0.0, 1.0), 10)
	_bar.visible = alive


func _die() -> void:
	alive = false
	collision_layer = 0
	remove_from_group("creatures")
	_play("death", 1.0, true)
	Sfx.play("fall", global_position)
	Game.actor_died.emit(self)
	var fade := create_tween()
	fade.tween_interval(4.0)
	fade.tween_property(self, "position:y", position.y - 1.6, 2.5)
	fade.tween_callback(queue_free)
