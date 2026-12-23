class_name Shot
extends Node3D
## Something that flies and hurts: an arrow, a fireball. In game.json, on a weapon or a creature:
##   "shot": {"model": "adventurers/arrow"} or {"colour": "#ff7a2a", "size": 0.22}, and "speed": 20,
##           "blast": metres (hurts everyone around), "heavy": 0-1 (how much it falls)

var _way := Vector3.FORWARD
var _speed := 20.0
var _hurts := 10.0
var _mine := true
var _about: Dictionary = {}
var _life := 3.5
var _fall := 0.0


static func fire(from: Vector3, way: Vector3, about: Dictionary, hurts: float, mine: bool) -> Shot:
	var made := Shot.new()
	made._about = about
	made._way = way.normalized()
	made._speed = float(about.get("speed", 20.0))
	made._hurts = hurts
	made._mine = mine
	Game.world.add_child(made)
	made.global_position = from + made._way * 0.7
	Sfx.play("whoosh", from)
	return made


func _ready() -> void:
	if _about.has("model"):
		var scene := Game.world.model(_about.model)
		if scene:
			var look: Node3D = scene.instantiate()
			look.rotation_degrees.x = -90.0
			add_child(look)
	else:
		var colour := Color(String(_about.get("colour", "#ff7a2a")))
		var size := float(_about.get("size", 0.2))
		var ball := MeshInstance3D.new()
		ball.mesh = SphereMesh.new()
		ball.mesh.radius = size
		ball.mesh.height = size * 2.0
		var glow := StandardMaterial3D.new()
		glow.albedo_color = colour
		glow.emission_enabled = true
		glow.emission = colour
		glow.emission_energy_multiplier = 5.0
		ball.material_override = glow
		add_child(ball)
		var lamp := OmniLight3D.new()
		lamp.light_color = colour
		lamp.light_energy = 2.2
		lamp.omni_range = 7.0
		add_child(lamp)


func _physics_process(delta: float) -> void:
	_life -= delta
	_fall += float(_about.get("heavy", 0.0)) * 9.0 * delta
	var step := (_way * _speed + Vector3(0, -_fall, 0)) * delta
	var from := global_position
	if step.length() > 0.001 and absf(step.normalized().dot(Vector3.UP)) < 0.99:
		look_at(from + step)
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, from + step, 1 | (4 if _mine else 2)))
	if hit.is_empty() and _life > 0.0 and (Game.world.inside(from) or from.y > Game.world.ground(from.x, from.z)):
		global_position = from + step
		return
	_land(hit.get("position", from), hit.get("collider"))


func _land(where: Vector3, met: Object) -> void:
	var blast := float(_about.get("blast", 0.0))
	if blast > 0.0:
		if _mine:
			for foe: Node3D in get_tree().get_nodes_in_group("creatures"):
				if foe.global_position.distance_to(where) < blast + 0.6:
					foe.damage(_hurts, global_position)
		elif Game.player.global_position.distance_to(where) < blast + 0.6:
			Game.player.damage(_hurts, global_position)
	elif _mine and met is Actor:
		met.damage(_hurts, global_position)
	elif not _mine and met is Player:
		met.damage(_hurts, global_position - _way * 2.0)
	Sfx.play("hit" if met is Actor or met is Player else "fall", where)
	queue_free()
