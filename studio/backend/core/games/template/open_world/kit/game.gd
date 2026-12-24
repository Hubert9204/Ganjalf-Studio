extends Node
## The state of the game, and the calls game code uses. Autoloaded as ``Game``.
##
##   Game.player, Game.world, Game.hud
##   Game.give("coin", 5)   Game.take("key")   Game.count("coin")
##   Game.start_quest("lost_ring")   Game.quest_done("lost_ring")
##   Game.spawn("skeleton", position)   Game.say("Text")   Game.flag("gate_open")
##   Game.when(seconds, callable)
##
## Everything the game contains is data, in game.json; the rules that data cannot say go in
## game/game.gd, whose functions are called when things happen.

signal item_changed(id: String, count: int)
signal quest_changed(id: String)
signal actor_died(actor: Actor)
signal talked(id: String)
signal place_entered(place_name: String)
signal used(id: String)
signal flag_changed(flag: String, value: Variant)
signal hurt(amount: float)

const SAVE := "user://save.json"
const SETTINGS := "user://settings.json"
const TEXTS := {
	"it": {"play": "Inizia", "continue": "Continua", "options": "Opzioni", "quit": "Esci", "resume": "Riprendi", "title": "Menu iniziale", "back": "Indietro", "quality": "Grafica", "low": "Bassa", "medium": "Media", "high": "Alta", "ultra": "Ultra", "volume": "Volume", "mouse": "Sensibilità mouse", "fullscreen": "Schermo intero", "on": "Sì", "off": "No", "map": "Mappa", "bag": "Inventario", "quests": "Missioni", "empty": "Ancora vuoto", "talk": "Parla con %s", "take": "Prendi %s", "open": "Apri", "use": "Usa", "dead": "Sei caduto", "again": "Riprova", "new_quest": "Nuova missione", "done_quest": "Missione compiuta", "got": "Ottenuto: %s", "saved": "Partita salvata", "the_end": "Fine", "bye": "Arrivederci", "accept": "Ci penso io", "later": "Non ora", "locked": "Serve: %s", "discovered": "Luogo scoperto", "equip": "impugna", "eat": "usa", "enter": "Entra:", "leave": "Esci", "shop": "Vediamo la merce", "nothing": "Nient'altro", "poor": "Non hai abbastanza %s", "price": "%s — %d %s", "keys": "WASD muovi · Mouse guarda · Clic attacca · Destro para · Spazio salta · Maiusc corri · Ctrl schiva · E interagisci · I inventario · M mappa · J missioni · F5 salva · Esc menu", "wait": "Preparo il mondo…", "smoother": "Grafica %s, per restare fluidi"},
	"en": {"play": "Play", "continue": "Continue", "options": "Options", "quit": "Quit", "resume": "Resume", "title": "Main menu", "back": "Back", "quality": "Graphics", "low": "Low", "medium": "Medium", "high": "High", "ultra": "Ultra", "volume": "Volume", "mouse": "Mouse sensitivity", "fullscreen": "Full screen", "on": "On", "off": "Off", "map": "Map", "bag": "Inventory", "quests": "Quests", "empty": "Nothing yet", "talk": "Talk to %s", "take": "Take %s", "open": "Open", "use": "Use", "dead": "You have fallen", "again": "Try again", "new_quest": "New quest", "done_quest": "Quest complete", "got": "Received: %s", "saved": "Game saved", "the_end": "The end", "bye": "Goodbye", "accept": "Leave it to me", "later": "Not now", "locked": "Needs: %s", "discovered": "Place discovered", "equip": "wield", "eat": "use", "enter": "Enter", "leave": "Leave", "shop": "Show me your goods", "nothing": "Nothing else", "poor": "You do not have enough %s", "price": "%s — %d %s", "keys": "WASD move · Mouse look · Click attack · Right block · Space jump · Shift run · Ctrl dodge · E interact · I inventory · M map · J quests · F5 save · Esc menu", "wait": "Preparing the world…", "smoother": "Graphics %s, to stay smooth"},
}

var data: Dictionary = {}  ## game.json
var land: Dictionary = {}  ## world.json
var world: World
var player: Player
var _outlook: Camera3D  ## what is seen behind the title
var hud: Hud
var rules: Node  ## game/game.gd
var items: Dictionary = {}
var quests: Dictionary = {}  ## id -> {"step": index, "count": n, "done": bool}
var flags: Dictionary = {}
var friends: Dictionary = {}  ## who goes with the player: id -> Actor
var gone: Dictionary = {}  ## things taken or killed for good
var seen: Dictionary = {}  ## places visited
var people: Dictionary = {}  ## character id -> Actor
var playing := false
var settings := {"quality": "high", "volume": 0.8, "mouse": 1.0, "fullscreen": false, "chosen": false}  ## chosen: the player set the quality

var _library: Dictionary = {}
var _where := ""
var _groups: Array = []


func _enter_tree() -> void:
	data = _read("res://game.json")
	land = _read("res://world.json")
	_library = _read("res://assets/library.json")
	var kept: Variant = JSON.parse_string(FileAccess.get_file_as_string(SETTINGS)) if FileAccess.file_exists(SETTINGS) else null
	if kept is Dictionary:
		settings.merge(kept, true)
	_keys()
	if data.get("player", {}).get("targeting", false):
		bind("target", [KEY_TAB])
	for action: String in data.get("keys", {}):
		var wanted: Variant = data.keys[action]
		var names: Array = wanted if wanted is Array else [wanted]
		bind(action, names.map(func(n: Variant) -> Key: return OS.find_keycode_from_string(str(n))))


func _read(path: String) -> Dictionary:
	if not FileAccess.file_exists(path):
		return {}
	var found: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	if found is Dictionary:
		return found
	push_error("%s is not valid JSON" % path)
	return {}


func _keys() -> void:
	var keys := {
		"forward": [KEY_W, KEY_UP], "back": [KEY_S, KEY_DOWN], "left": [KEY_A, KEY_LEFT], "right": [KEY_D, KEY_RIGHT],
		"jump": [KEY_SPACE], "run": [KEY_SHIFT], "dodge": [KEY_CTRL], "use": [KEY_E], "bag": [KEY_I, KEY_TAB],
		"map": [KEY_M], "journal": [KEY_J], "save": [KEY_F5], "pause": [KEY_ESCAPE], "attack": [], "block": [], "reload": [KEY_R]}
	var pad := {"jump": JOY_BUTTON_A, "dodge": JOY_BUTTON_B, "use": JOY_BUTTON_X, "bag": JOY_BUTTON_Y, "map": JOY_BUTTON_BACK, "pause": JOY_BUTTON_START, "attack": JOY_BUTTON_RIGHT_SHOULDER, "block": JOY_BUTTON_LEFT_SHOULDER, "run": JOY_BUTTON_LEFT_STICK}
	for action: String in keys:
		if not InputMap.has_action(action):
			InputMap.add_action(action, 0.25)
		for code: Key in keys[action]:
			var key := InputEventKey.new()
			key.physical_keycode = code
			InputMap.action_add_event(action, key)
		if pad.has(action):
			var button := InputEventJoypadButton.new()
			button.button_index = pad[action]
			InputMap.action_add_event(action, button)
	for pair: Array in [["attack", MOUSE_BUTTON_LEFT], ["block", MOUSE_BUTTON_RIGHT]]:
		var click := InputEventMouseButton.new()
		click.button_index = pair[1]
		InputMap.action_add_event(pair[0], click)
	for axis: Array in [["left", JOY_AXIS_LEFT_X, -1.0], ["right", JOY_AXIS_LEFT_X, 1.0], ["forward", JOY_AXIS_LEFT_Y, -1.0], ["back", JOY_AXIS_LEFT_Y, 1.0]]:
		var stick := InputEventJoypadMotion.new()
		stick.axis = axis[1]
		stick.axis_value = axis[2]
		InputMap.action_add_event(axis[0], stick)


## Gives an action its keys, and takes them from whatever used them: Game.bind("target", [KEY_TAB]).
## A new name makes a new action, for Input.is_action_just_pressed and the like.
func bind(action: String, keys: Array) -> void:
	if not InputMap.has_action(action):
		InputMap.add_action(action, 0.25)
	for old: InputEvent in InputMap.action_get_events(action):
		if old is InputEventKey:
			InputMap.action_erase_event(action, old)
	for code: Key in keys:
		for other: StringName in InputMap.get_actions():
			if String(other).begins_with("ui_"):
				continue
			for event: InputEvent in InputMap.action_get_events(other):
				if event is InputEventKey and event.physical_keycode == code:
					InputMap.action_erase_event(other, event)
		var key := InputEventKey.new()
		key.physical_keycode = code
		InputMap.action_add_event(action, key)


## A text of the interface, in the language game.json asks for ("texts" there replaces any of them).
func text(key: String) -> String:
	var own: Dictionary = data.get("texts", {})
	var language: Dictionary = TEXTS.get(data.get("language", "it"), TEXTS.en)
	return own.get(key, language.get(key, key))


func model_path(asset: String) -> String:
	if asset.ends_with(".glb") or asset.ends_with(".gltf") or asset.ends_with(".tscn"):
		return asset if asset.begins_with("res://") else "res://" + asset
	return _library.get(asset, {}).get("path", "res://assets/library/%s.glb" % asset)


func model_scale(asset: String) -> float:
	return _library.get(asset, {}).get("scale", 1.0)


# ---------------------------------------------------------------- starting

## Called by the world once it stands: puts in the people, creatures and things of game.json.
func begin() -> void:
	player = world.player
	hud = Hud.new()
	add_child(hud)
	if ResourceLoader.exists("res://game/game.gd"):
		rules = load("res://game/game.gd").new()
		rules.name = "Rules"
		add_child(rules)
	for id: String in data.get("characters", {}):
		_add_person(id, data.characters[id])
	for i in data.get("pickups", []).size():
		_add_pickups(i, data.pickups[i])
	for i in data.get("chests", []).size():
		_add_chest(i, data.chests[i])
	for group: Dictionary in data.get("spawns", []):
		_groups.append({"data": group, "actors": [], "again": 0.0, "middle": _middle(group)})
	actor_died.connect(_count_kill)
	apply_settings()
	call_rule("ready")
	hud.show_title()
	_look_out()


## Behind the title the open land is seen, not whatever stands right before the player's eyes.
func _look_out() -> void:
	for n in 2:  # the walls answer to a ray only from the second step on
		await get_tree().physics_frame
	if playing or world.inside(player.global_position):
		return
	var best := 25.0
	var from := Vector3.INF
	var way := Vector3.FORWARD
	for step: Vector2 in [Vector2.ZERO, Vector2(14, 0), Vector2(-14, 0), Vector2(0, 14), Vector2(0, -14)]:
		var eye := world.on_ground(player.global_position.x + step.x, player.global_position.z + step.y, 6.5)
		if world.is_blocked(eye, 1.5):
			continue
		for n in 16:
			var ahead := Vector3.FORWARD.rotated(Vector3.UP, TAU * n / 16.0)
			var free := 160.0
			for turn: float in [-0.5, -0.25, 0.0, 0.25, 0.5]:
				free = minf(free, world.free_way(eye, ahead.rotated(Vector3.UP, turn) + Vector3(0, -0.02, 0), 160.0))
			# Among the open sides, the one with a place to go to.
			for one: Dictionary in world.layout.places:
				var there := Vector3(one.x - eye.x, 0, one.z - eye.z)
				if there.length() > 25.0 and there.length() < 400.0 and there.normalized().dot(ahead) > 0.93:
					free *= 1.25
					break
			if free > best:
				best = free
				from = eye
				way = ahead
	if from == Vector3.INF or playing:
		return
	_outlook = Camera3D.new()
	_outlook.fov = 62
	_outlook.far = 6000.0
	world.add_child(_outlook)
	_outlook.global_position = from
	_outlook.look_at(from + way * 20.0 - Vector3(0, 1.6, 0))
	_outlook.make_current()
	if world.terrain:
		world.terrain.set_camera(_outlook)


## A new game, from the title.
func start_new() -> void:
	items = {}
	quests = {}
	flags = {}
	gone = {}
	seen = {}
	for id: String in data.get("player", {}).get("items", {}):
		give(id, int(data.player.items[id]), true)
	var weapon: String = data.get("player", {}).get("weapon", "")
	if weapon and data.get("items", {}).has(weapon):
		if count(weapon) == 0:
			give(weapon, 1, true)
		player.wield(weapon)
	_go_with(data.get("companions", []))
	_play()
	call_rule("started")
	for id: String in data.get("quests", {}):
		if data.quests[id].get("auto", false):
			start_quest(id)


func _play() -> void:
	playing = true
	if _outlook:
		_outlook.queue_free()
		_outlook = null
		player.camera.make_current()
		if world.terrain:
			world.terrain.set_camera(player.camera)
	get_tree().paused = false
	hud.close()
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func call_rule(what: String, args: Array = []) -> Variant:
	if rules and rules.has_method(what):
		return rules.callv(what, args)
	return null


func _middle(group: Dictionary) -> Vector3:
	if group.has("place"):
		var place := world.place(group.place)
		if place.is_empty():
			push_error("game.json: there is no place called %s" % group.place)
			return Vector3.INF
		if place.has("inside"):
			return world.room(group.place, int(group.get("room", -1)))
		return Vector3(place.x, place.y, place.z)
	if group.has("at"):
		return world.on_ground(group.at[0], group.at[1])
	return Vector3.INF


func _spot(entry: Dictionary, spread: float) -> Vector3:
	var middle := _middle(entry)
	if middle == Vector3.INF:
		return world.free_spot(Vector3.ZERO, world.half * 0.7)
	if entry.has("offset"):
		if world.inside(middle):
			return middle + Vector3(float(entry.offset[0]), 0, float(entry.offset[1]))
		return world.on_ground(middle.x + float(entry.offset[0]), middle.z + float(entry.offset[1]))
	return world.free_spot(middle, 5.0 if entry.has("room") else spread, 3.0)


func _add_person(id: String, who: Dictionary) -> void:
	var person := Actor.new()
	person.setup(id, who, "person")
	world.add_child(person)
	seed(hash(id))
	person.global_position = _spot(who, 9.0)
	person.home = person.global_position
	person.rotation.y = deg_to_rad(float(who.get("turn", randf() * 360.0)))
	people[id] = person


func _add_pickups(index: int, entry: Dictionary) -> void:
	seed(index * 77 + 5)
	for n in int(entry.get("count", 1)):
		var spot := _spot(entry, float(entry.get("radius", 14.0)))
		put_item(entry.item, spot, int(entry.get("amount", 1)), "pickup/%d/%d" % [index, n])


func _add_chest(index: int, entry: Dictionary) -> void:
	seed(index * 31 + 9)
	var chest := Thing.new()
	chest.key = "chest/%d" % index
	chest.kind = "chest"
	chest.contents = entry.get("items", {})
	chest.needs = entry.get("needs", "")
	chest.asset = entry.get("model", "dungeon/chest")
	world.add_child(chest)
	chest.global_position = _spot(entry, 8.0)
	chest.rotation.y = deg_to_rad(float(entry.get("turn", randf() * 360.0)))


## Leaves an item on the ground.
func put_item(id: String, where: Vector3, amount := 1, key := "") -> Node3D:
	var thing := Thing.new()
	thing.kind = "item"
	thing.item = id
	thing.amount = amount
	thing.key = key
	thing.asset = data.get("items", {}).get(id, {}).get("model", "")
	world.add_child(thing)
	thing.global_position = where
	return thing


## A creature of game.json, alive at a position.
func spawn(kind: String, where: Vector3) -> Actor:
	var about: Dictionary = data.get("creatures", {}).get(kind, {})
	if about.is_empty():
		push_error("game.json has no creature %s" % kind)
		return null
	var one := Actor.new()
	one.setup(kind, about, about.get("behaviour", "hostile"))
	world.add_child(one)
	one.global_position = where + Vector3(0, 0.2, 0)
	one.home = one.global_position
	return one


## A creature of game.json joins the player and stays: "companions" there, or a rule, when it is won over.
func befriend(kind: String) -> Actor:
	if friends.has(kind) or not data.get("creatures", {}).has(kind):
		return friends.get(kind)
	var one := Actor.new()
	one.setup(kind, data.creatures[kind], "friend")
	world.add_child(one)
	var here := player.global_position
	one.global_position = here + Vector3(1.2, 0.3, 1.2) if world.inside(here) else world.free_spot(here, 4.0, 1.5) + Vector3(0, 0.3, 0)
	friends[kind] = one
	return one


## These and no others are with the player.
func _go_with(kinds: Array) -> void:
	for kind: String in friends.keys():
		if kind not in kinds:
			part_from(kind)
	for kind: String in kinds:
		befriend(kind)


func part_from(kind: String) -> void:
	if friends.has(kind):
		friends[kind].queue_free()
		friends.erase(kind)


## Calls ``what`` after some seconds of play.
func when(seconds: float, what: Callable) -> void:
	get_tree().create_timer(seconds, false).timeout.connect(what)


func _physics_process(delta: float) -> void:
	if not playing or player == null:
		return
	var here := player.global_position
	for i in _groups.size():
		var group: Dictionary = _groups[i]
		group.actors = group.actors.filter(func(a: Variant) -> bool: return is_instance_valid(a) and a.alive)
		var about: Dictionary = group.data
		var wild: bool = group.middle == Vector3.INF
		var away: float = 0.0 if wild else Vector2(group.middle.x - here.x, group.middle.z - here.z).length()
		if world.inside(here) != (not wild and world.inside(group.middle)):
			away = 999.0  # nobody waits indoors while the player is out, or the other way round
		var wanted := int(about.get("count", 3))
		if group.again > 0.0:
			group.again -= delta
		elif away < 130.0 and group.actors.size() < wanted and not gone.has("spawn/%d" % i):
			if about.get("when", "") == "night" and not world.is_night():
				continue
			var spot: Vector3 = world.free_spot(here, 95.0, 45.0) if wild else world.free_spot(group.middle, 5.0 if about.has("room") else float(about.get("radius", 16.0)), 2.0)
			if spot.distance_to(here) > 9.0:
				var made := spawn(about.creature, spot)
				if made:
					made.set_meta("group", i)
					group.actors.append(made)
		for actor: Actor in group.actors:
			if actor.global_position.distance_to(here) > 170.0:
				actor.queue_free()
	var place := world.place_at(here)
	var called: String = place.get("name", "")
	if called != _where:
		_where = called
		if called:
			if not seen.has(called):
				seen[called] = true
				hud.banner(called, text("discovered"))
				Sfx.play("discover")
			place_entered.emit(called)
			call_rule("entered", [called])
			_advance("reach", called, 1)
	call_rule("tick", [delta])


# ---------------------------------------------------------------- items

func give(id: String, amount := 1, quiet := false) -> void:
	items[id] = int(items.get(id, 0)) + amount
	item_changed.emit(id, items[id])
	if not quiet:
		var label := item_name(id)
		hud.toast(text("got") % (label if amount == 1 else "%s ×%d" % [label, amount]))
		Sfx.play("pickup")
	_advance("collect", id, amount)


func take(id: String, amount := 1) -> bool:
	if count(id) < amount:
		return false
	items[id] -= amount
	if items[id] <= 0:
		items.erase(id)
	item_changed.emit(id, count(id))
	return true


func count(id: String) -> int:
	return int(items.get(id, 0))


func item_name(id: String) -> String:
	return data.get("items", {}).get(id, {}).get("name", id.capitalize())


## Uses an item from the bag: food heals, a weapon is wielded, the rest asks game/game.gd.
func use_item(id: String) -> void:
	var about: Dictionary = data.get("items", {}).get(id, {})
	match about.get("kind", ""):
		"food":
			if take(id):
				player.heal(float(about.get("heal", 20)))
				Sfx.play("eat")
		"weapon":
			player.wield(id)
			Sfx.play("draw")
		_:
			call_rule("used_item", [id])


# ---------------------------------------------------------------- quests

func quest(id: String) -> Dictionary:
	return data.get("quests", {}).get(id, {})


func quest_active(id: String) -> bool:
	return quests.has(id) and not quests[id].done


func quest_done(id: String) -> bool:
	return quests.has(id) and quests[id].done


func quest_open(id: String) -> bool:
	var after: String = quest(id).get("after", "")
	return not quests.has(id) and (after == "" or quest_done(after))


func start_quest(id: String) -> void:
	if quests.has(id) or quest(id).is_empty():
		return
	quests[id] = {"step": 0, "count": 0, "done": false}
	hud.banner(quest(id).name, text("new_quest"))
	Sfx.play("quest")
	_enter_step(id)
	quest_changed.emit(id)
	call_rule("quest_started", [id])


func quest_step(id: String) -> Dictionary:
	var steps: Array = quest(id).get("steps", [])
	var at: int = quests[id].step
	return steps[at] if at < steps.size() else {}


func _enter_step(id: String) -> void:
	var step := quest_step(id)
	quests[id].count = 0
	if step.get("kind", "") == "collect":
		quests[id].count = mini(count(step.target), int(step.get("count", 1)))
	_check_step(id)


func _advance(kind: String, target: String, amount: int) -> void:
	for id: String in quests.keys():
		if not quest_active(id):
			continue
		var step := quest_step(id)
		if step.get("kind", "") != kind or step.get("target", "") != target:
			continue
		quests[id].count = count(target) if kind == "collect" else int(quests[id].count) + amount
		quest_changed.emit(id)
		_check_step(id)


## Finishes a step whose kind is "custom": call it from game/game.gd.
func finish_step(id: String) -> void:
	if quest_active(id):
		quests[id].count = int(quest_step(id).get("count", 1))
		_check_step(id)


func _check_step(id: String) -> void:
	var step := quest_step(id)
	if step.is_empty() or int(quests[id].count) < int(step.get("count", 1)):
		return
	if step.get("kind", "") == "collect" and step.get("give", false):
		take(step.target, int(step.get("count", 1)))
	quests[id].step += 1
	quests[id].count = 0
	if quest_step(id).is_empty():
		quests[id].done = true
		hud.banner(quest(id).name, text("done_quest"))
		Sfx.play("done")
		for reward: String in quest(id).get("reward", {}):
			var amount := int(quest(id).reward[reward])
			if call_rule("reward", [reward, amount]) != true:
				give(reward, amount)
		call_rule("quest_finished", [id])
		if data.get("ending", {}).get("after", "") == id:
			when(4.0, func() -> void: hud.show_ending())
	else:
		Sfx.play("step")
		_enter_step(id)
	quest_changed.emit(id)


func _count_kill(actor: Actor) -> void:
	_advance("kill", actor.id, 1)
	call_rule("died", [actor])
	for drop: String in actor.about.get("drops", {}):
		if randf() < float(actor.about.drops[drop]):
			put_item(drop, actor.global_position + Vector3(randf() - 0.5, 0.1, randf() - 0.5))
	if actor.has_meta("group"):
		var i: int = actor.get_meta("group")
		var again := float(_groups[i].data.get("respawn", 0.0))
		if again > 0.0:
			_groups[i].again = again
		elif _groups[i].actors.filter(func(a: Variant) -> bool: return is_instance_valid(a) and a.alive).is_empty():
			gone["spawn/%d" % i] = true
		else:
			_groups[i].data = _groups[i].data.duplicate()
			_groups[i].data.count = int(_groups[i].data.get("count", 3)) - 1


# ---------------------------------------------------------------- talking

## Opens the conversation with a character of game.json.
func talk(id: String) -> void:
	var who: Dictionary = data.characters[id]
	var called: String = who.get("name", id.capitalize())
	talked.emit(id)
	if call_rule("talk", [id]) == true:
		return
	for quest_id: String in data.get("quests", {}):
		var about := quest(quest_id)
		if quest_active(quest_id):
			var step := quest_step(quest_id)
			if step.get("kind", "") == "talk" and step.get("target", "") == id:
				hud.talk(called, step.get("lines", ["…"]), [], func(_i: int) -> void: _advance("talk", id, 1))
				return
			if about.get("giver", "") == id and about.has("waiting"):
				hud.talk(called, about.waiting)
				return
		elif quest_open(quest_id) and about.get("giver", "") == id:
			hud.talk(called, about.get("intro", ["…"]), [text("accept"), text("later")], func(i: int) -> void:
				if i == 0:
					start_quest(quest_id))
			return
	if who.has("shop"):
		hud.talk(called, _small_talk(who), [text("shop"), text("bye")], func(i: int) -> void:
			if i == 0:
				open_shop(id))
		return
	hud.talk(called, _small_talk(who))


## What a character sells: "shop": {"apple": 5} in game.json, paid in "money" (an item, "coin").
func open_shop(id: String) -> void:
	var who: Dictionary = data.characters[id]
	var money: String = data.get("money", "coin")
	var goods: Array = who.shop.keys()
	var choices: Array = goods.map(func(item: String) -> String:
		return text("price") % [item_name(item), int(who.shop[item]), item_name(money)])
	choices.append(text("nothing"))
	hud.talk(who.get("name", id), ["%s: %d" % [item_name(money), count(money)]], choices, func(i: int) -> void:
		if i >= goods.size():
			return
		if take(money, int(who.shop[goods[i]])):
			give(goods[i])
		else:
			say(text("poor") % item_name(money))
			Sfx.play("deny")
		open_shop(id))


func _small_talk(who: Dictionary) -> Array:
	var lines: Array = who.get("lines", ["…"])
	if lines.is_empty():
		return ["…"]
	if lines[0] is Array:
		return lines[randi() % lines.size()]
	return [lines[randi() % lines.size()]]


func say(message: String, seconds := 4.0) -> void:
	hud.toast(message, seconds)


func flag(name_: String, value: Variant = null) -> Variant:
	if value != null:
		flags[name_] = value
		flag_changed.emit(name_, value)
	return flags.get(name_, false)


# ---------------------------------------------------------------- saving and settings

func can_continue() -> bool:
	return FileAccess.file_exists(SAVE)


func save_game() -> void:
	var here := player.global_position
	var file := FileAccess.open(SAVE, FileAccess.WRITE)
	file.store_string(JSON.stringify({"items": items, "quests": quests, "flags": flags, "gone": gone, "seen": seen, "friends": friends.keys(), "at": [here.x, here.y, here.z], "health": player.health, "weapon": player.weapon, "hour": world.hour, "day": world.day, "weather": world.weather}))
	hud.toast(text("saved"))


func load_game() -> void:
	var kept: Variant = JSON.parse_string(FileAccess.get_file_as_string(SAVE))
	if not kept is Dictionary:
		start_new()
		return
	items = kept.items
	quests = kept.quests
	flags = kept.flags
	gone = kept.gone
	seen = kept.seen
	for one: Dictionary in quests.values():
		one.step = int(one.step)
	player.global_position = Vector3(kept.at[0], kept.at[1] + 0.3, kept.at[2])
	player.health = kept.health
	if kept.weapon:
		player.wield(kept.weapon)
	world.hour = kept.hour
	world.day = int(kept.day)
	world.weather = kept.weather
	get_tree().call_group("things", "check_gone")
	world.stream(true)
	_go_with(kept.get("friends", []))
	_play()
	call_rule("loaded")


func apply_settings() -> void:
	var level: String = settings.quality
	var root := get_viewport()
	var rank: int = ["low", "medium", "high", "ultra"].find(level)
	world.set_grass([0, 30000, 70000, 140000][rank])
	root.scaling_3d_mode = Viewport.SCALING_3D_MODE_FSR2 if rank == 0 else Viewport.SCALING_3D_MODE_BILINEAR
	root.scaling_3d_scale = [0.67, 1.0, 1.0, 1.0][rank]
	root.msaa_3d = [Viewport.MSAA_DISABLED, Viewport.MSAA_DISABLED, Viewport.MSAA_2X, Viewport.MSAA_4X][rank]
	RenderingServer.directional_shadow_atlas_set_size([2048, 2048, 4096, 8192][rank], true)
	world._env.ssao_enabled = rank >= 1
	world._env.ssil_enabled = rank >= 2 and world.is_realistic()
	world._env.ssr_enabled = rank >= 3 and world.is_realistic()
	world._env.volumetric_fog_enabled = false
	world._sun.directional_shadow_max_distance = [90.0, 130.0, 190.0, 260.0][rank]
	AudioServer.set_bus_volume_db(0, linear_to_db(maxf(settings.volume, 0.0001)))
	if not Probe.active:
		get_window().mode = Window.MODE_FULLSCREEN if settings.fullscreen else Window.MODE_WINDOWED
		var file := FileAccess.open(SETTINGS, FileAccess.WRITE)
		if file:
			file.store_string(JSON.stringify(settings))
