class_name Thing
extends Node3D
## Something the player can take or open: an item on the ground, a chest, a dungeon's door.

var kind := "item"
var asset := ""
var item := ""
var amount := 1
var key := ""
var contents: Dictionary = {}
var needs := ""

var _look: Node3D
var _opened := false


func _ready() -> void:
	add_to_group("things")
	add_to_group("usable")
	if kind == "item" and not asset and ResourceLoader.exists(Game.model_path("pouch")):
		asset = "pouch"
	if asset:
		var scene: PackedScene = Game.world.model(asset)
		if scene:
			_look = scene.instantiate()
			_look.scale = Vector3.ONE * Game.model_scale(asset)
			add_child(_look)
			if kind == "item":
				_fit()
	if kind == "item":
		if _look == null:
			var ball := MeshInstance3D.new()
			ball.mesh = SphereMesh.new()
			ball.mesh.radius = 0.16
			ball.mesh.height = 0.32
			_look = ball
			add_child(ball)
		var glow := OmniLight3D.new()
		glow.light_color = Color(1.0, 0.85, 0.5)
		glow.light_energy = 0.7
		glow.omni_range = 2.6
		glow.position.y = 0.7
		glow.distance_fade_enabled = true
		glow.distance_fade_begin = 30.0
		add_child(glow)
	elif kind == "chest":
		Game.world._make_solid(self, "thing/" + asset)
	else:
		_dark_door()
	check_gone()


func check_gone() -> void:
	if key and Game.gone.has(key):
		if kind == "item":
			queue_free()
		else:
			_open(true)


func _process(_delta: float) -> void:
	if kind == "item" and _look:
		var t := Time.get_ticks_msec() * 0.001 + position.x
		_look.position.y = 0.45 + sin(t * 2.0) * 0.1
		_look.rotation.y = t


## What lies on the ground to be taken is seen, not as large as a carpet or a wardrobe may be.
func _fit() -> void:
	var box := AABB()
	for mesh: MeshInstance3D in _look.find_children("*", "MeshInstance3D", true, false):
		var part := _look.global_transform.affine_inverse() * mesh.global_transform * mesh.get_aabb()
		box = part if box.size == Vector3.ZERO else box.merge(part)
	var largest := maxf(box.size.x, maxf(box.size.y, box.size.z)) * _look.scale.x
	var most := 1.1 if Game.data.get("items", {}).get(item, {}).get("kind", "") == "weapon" else 0.55
	if largest > most:
		_look.scale *= most / largest


## The way in and out of a dungeon: darkness in a frame, that takes the player across.
func _dark_door() -> void:
	var dark := MeshInstance3D.new()
	var sheet := QuadMesh.new()
	sheet.size = Vector2(2.6, 3.3)
	dark.mesh = sheet
	dark.position.y = 1.5
	var look := StandardMaterial3D.new()
	look.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	look.cull_mode = BaseMaterial3D.CULL_DISABLED
	look.albedo_color = Color(0.01, 0.012, 0.02) if item == "in" else Color(0.75, 0.86, 1.0)
	dark.material_override = look
	add_child(dark)
	var glow := OmniLight3D.new()
	glow.light_color = Color(0.45, 0.65, 1.0)
	glow.light_energy = 0.5 if item == "in" else 1.6
	glow.omni_range = 6.0
	glow.position = Vector3(0, 1.6, 0.8)
	add_child(glow)


func prompt() -> String:
	if kind == "door":
		return "%s %s" % [Game.text("enter"), key] if item == "in" else Game.text("leave")
	if kind == "chest":
		return "" if _opened else Game.text("open")
	return Game.text("take") % Game.item_name(item)


func use() -> void:
	if kind == "door":
		Game.hud.curtain(func() -> void:
			var to := Game.world.room(key, 0) if item == "in" else Game.world.on_ground(Game.world.place(key).x, Game.world.place(key).z + 3.0)
			Game.player.global_position = to + Vector3(0, 0.3, 0)
			Game.player.velocity = Vector3.ZERO
			Game.player.look(0.0 if item == "in" else 180.0)
			Game.world.stream(true))
		Sfx.play("chest")
		return
	if kind == "item":
		if key:
			Game.gone[key] = true
		remove_from_group("usable")
		Game.give(item, amount)
		queue_free()
		return
	if _opened:
		return
	if needs and Game.count(needs) == 0:
		Game.say(Game.text("locked") % Game.item_name(needs))
		Sfx.play("deny")
		return
	Game.gone[key] = true
	_open(false)
	for id: String in contents:
		Game.give(id, int(contents[id]))
	Game.used.emit(key)


func _open(at_once: bool) -> void:
	_opened = true
	remove_from_group("usable")
	var lid := find_child("*lid*", true, false) as Node3D
	if lid == null:
		return
	if at_once:
		lid.rotation.x = -1.9
	else:
		create_tween().tween_property(lid, "rotation:x", -1.9, 0.7).set_trans(Tween.TRANS_BACK)
		Sfx.play("chest")
