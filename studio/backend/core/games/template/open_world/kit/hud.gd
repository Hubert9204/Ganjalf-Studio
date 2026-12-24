class_name Hud
extends CanvasLayer
## Everything drawn over the world: bars, compass, quest line, talk box, bag, map, menus.
## Colours come from "look" in game.json: {"accent": "#e0b354", "paper": "#14181f", "ink": "#f3ead8"}.

var accent := Color("e0b354")
var paper := Color("12161d")
var ink := Color("f4ecdb")

var _root: Control
var _bars: Control
var _compass: Control
var _tracker: RichTextLabel
var _prompt: Label
var _toasts: VBoxContainer
var _banner: VBoxContainer
var _screen: Control  ## the open menu, bag or map
var _open := ""
var _box: PanelContainer
var _said := {"lines": [], "at": 0, "choices": [], "then": Callable()}
var _title_font := SystemFont.new()
var _hurt: ColorRect
var _banner_tween: Tween
var _more: Dictionary = {}
var _slots: Array = []
var _hotbar: Control


const LEVELS: Array[String] = ["low", "medium", "high", "ultra"]

var _opened := -1  ## the frame a window was opened in
var _watched := 0.0  ## seconds of play since the speed was last judged
var _frame := 0.0  ## seconds a frame takes, smoothed
var _speed: Label  ## F3


func _ready() -> void:
	layer = 10
	process_mode = Node.PROCESS_MODE_ALWAYS
	var look: Dictionary = Game.data.get("look", {})
	accent = Color(String(look.get("accent", "#e0b354")))
	paper = Color(String(look.get("paper", "#12161d")))
	ink = Color(String(look.get("ink", "#f4ecdb")))
	_title_font.font_names = PackedStringArray(look.get("title_font", ["Cinzel", "Trajan Pro", "Georgia", "Noto Serif", "DejaVu Serif", "serif"]))
	_title_font.font_weight = 600
	_root = Control.new()
	_root.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_root.theme = _theme()
	add_child(_root)
	_hurt = ColorRect.new()
	_hurt.color = Color(0.7, 0.05, 0.02, 0.0)
	_hurt.set_anchors_preset(Control.PRESET_FULL_RECT)
	_hurt.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_root.add_child(_hurt)
	_bars = Control.new()
	_bars.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_LEFT)
	_bars.position += Vector2(36, -92)
	_bars.draw.connect(_draw_bars)
	_root.add_child(_bars)
	_compass = Control.new()
	_compass.set_anchors_and_offsets_preset(Control.PRESET_CENTER_TOP)
	_compass.draw.connect(_draw_compass)
	_root.add_child(_compass)
	_tracker = RichTextLabel.new()
	_tracker.bbcode_enabled = true
	_tracker.fit_content = true
	_tracker.scroll_active = false
	_tracker.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_tracker.set_anchors_and_offsets_preset(Control.PRESET_TOP_RIGHT)
	_tracker.offset_left = -392
	_tracker.offset_right = -32
	_tracker.offset_top = 30
	_tracker.add_theme_constant_override("outline_size", 5)
	_tracker.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.55))
	_root.add_child(_tracker)
	_prompt = Label.new()
	_prompt.set_anchors_and_offsets_preset(Control.PRESET_CENTER_BOTTOM)
	_prompt.offset_top = -210
	_prompt.offset_left = -300
	_prompt.offset_right = 300
	_prompt.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_prompt.add_theme_constant_override("outline_size", 7)
	_prompt.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.7))
	_root.add_child(_prompt)
	_toasts = VBoxContainer.new()
	_toasts.set_anchors_and_offsets_preset(Control.PRESET_CENTER_LEFT)
	_toasts.offset_left = 36
	_toasts.offset_right = 560
	_toasts.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_root.add_child(_toasts)
	_banner = VBoxContainer.new()
	_banner.set_anchors_and_offsets_preset(Control.PRESET_CENTER_TOP)
	_banner.offset_left = -500
	_banner.offset_right = 500
	_banner.offset_top = 160  # under the target
	_banner.modulate.a = 0.0
	_banner.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_root.add_child(_banner)
	Game.quest_changed.connect(func(_id: String) -> void: _track())
	Game.item_changed.connect(func(_id: String, _n: int) -> void: _track())
	Game.hurt.connect(func(_n: float) -> void:
		_hurt.color.a = 0.32
		create_tween().tween_property(_hurt, "color:a", 0.0, 0.5))


func _theme() -> Theme:
	var made := Theme.new()
	made.default_font_size = 20
	made.set_color("font_color", "Label", ink)
	made.set_color("default_color", "RichTextLabel", ink)
	var plate := StyleBoxFlat.new()
	plate.bg_color = Color(paper, 0.93)
	plate.border_color = Color(accent, 0.55)
	plate.set_border_width_all(1)
	plate.set_corner_radius_all(6)
	plate.set_content_margin_all(22)
	plate.shadow_color = Color(0, 0, 0, 0.35)
	plate.shadow_size = 16
	made.set_stylebox("panel", "PanelContainer", plate)
	for state: Array in [["normal", 0.0, 0.25], ["hover", 0.18, 0.9], ["pressed", 0.3, 1.0], ["focus", 0.12, 0.9]]:
		var key := StyleBoxFlat.new()
		key.bg_color = Color(accent, state[1])
		key.border_color = Color(accent, state[2])
		key.border_width_left = 3
		key.set_corner_radius_all(3)
		key.set_content_margin_all(10)
		key.content_margin_left = 18
		key.content_margin_right = 18
		made.set_stylebox(state[0], "Button", key)
	made.set_color("font_color", "Button", ink)
	made.set_color("font_hover_color", "Button", Color.WHITE)
	made.set_color("font_focus_color", "Button", Color.WHITE)
	return made


func _heading(words: String, size: int, colour := ink) -> Label:
	var made := Label.new()
	made.text = words
	made.add_theme_font_override("font", _title_font)
	made.add_theme_font_size_override("font_size", size)
	made.add_theme_color_override("font_color", colour)
	made.add_theme_constant_override("outline_size", 6)
	made.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.45))
	return made


func _button(words: String, what: Callable) -> Button:
	var made := Button.new()
	made.text = words
	made.alignment = HORIZONTAL_ALIGNMENT_LEFT
	made.pressed.connect(func() -> void:
		Sfx.play("click")
		what.call())
	return made


# ---------------------------------------------------------------- always there

func _process(delta: float) -> void:
	_watch_speed(delta)
	var showing := Game.playing and _open == ""
	for part: Control in [_bars, _compass, _tracker]:
		part.visible = showing
	if _hotbar:
		_hotbar.visible = showing
		_hotbar.queue_redraw()
	if showing:
		_bars.queue_redraw()
		_compass.queue_redraw()


## Lowers the quality by itself while the game does not run smoothly, unless the player chose it.
func _watch_speed(delta: float) -> void:
	if _speed:
		_speed.text = "%d fps · %s · %s · %d MB" % [Engine.get_frames_per_second(), RenderingServer.get_video_adapter_name(), Game.text(Game.settings.quality), RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED) >> 20]
	if not Game.playing or _open != "" or Probe.active or not get_window().has_focus():
		_watched = 0.0
		return
	_watched += delta
	_frame = delta if _watched < 3.0 else lerpf(_frame, minf(delta, 0.2), 0.02)
	var rank := LEVELS.find(Game.settings.quality)
	if _watched > 9.0 and _frame > 1.0 / 40.0 and rank > 0 and not Game.settings.get("chosen", false):
		_watched = 0.0
		Game.settings.quality = LEVELS[rank - 1]
		Game.apply_settings()
		toast(Game.text("smoother") % Game.text(Game.settings.quality).to_lower())


## Another bar over health and stamina: mana, a shield, experience. ``value`` gives 0..1, ``words``
## what is written on it. The same id again replaces it.
##   Game.hud.add_bar("mp", Color("4a7fd8"), func() -> float: return mp / most_mp, func() -> String: return "%d" % mp)
func add_bar(id: String, colour: Color, value: Callable, words := Callable()) -> void:
	_more[id] = [colour, value, words]


## Skills on keys 1 to 9, drawn at the bottom. Each slot: {"name": "Fuoco", "use": Callable,
## "ready": Callable giving 0..1 (left out: always ready), "colour": Color}.
func set_hotbar(slots: Array) -> void:
	_slots = slots
	if _hotbar == null:
		_hotbar = Control.new()
		_hotbar.set_anchors_and_offsets_preset(Control.PRESET_CENTER_BOTTOM)
		_hotbar.draw.connect(_draw_hotbar)
		_root.add_child(_hotbar)
		_root.move_child(_hotbar, 1)


func _draw_hotbar() -> void:
	var font := ThemeDB.fallback_font
	for i in _slots.size():
		var slot: Dictionary = _slots[i]
		var box := Rect2(-_slots.size() * 39.0 + i * 78.0, -104, 70, 70)
		var full := clampf(float((slot.ready as Callable).call()), 0.0, 1.0) if slot.has("ready") else 1.0
		_hotbar.draw_rect(box, Color(paper, 0.82))
		_hotbar.draw_rect(Rect2(box.position + Vector2(0, 70.0 * (1.0 - full)), Vector2(70, 70.0 * full)), Color(slot.get("colour", accent), 0.34))
		_hotbar.draw_rect(box, Color(accent, 0.9 if full >= 1.0 else 0.35), false, 2.0)
		_hotbar.draw_string(font, box.position + Vector2(6, 19), str(i + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 15, accent)
		_hotbar.draw_multiline_string(font, box.position + Vector2(4, 40), str(slot.get("name", "")), HORIZONTAL_ALIGNMENT_CENTER, 62, 13, 2, ink)


func _draw_target() -> void:
	var foe := Game.player.target
	if foe == null or not is_instance_valid(foe):
		return
	var font := ThemeDB.fallback_font
	var words: String = foe._tag.text if foe._tag else str(foe.about.get("name", foe.id))
	_compass.draw_rect(Rect2(-162, 94, 324, 46), Color(paper, 0.8))
	_compass.draw_string(font, Vector2(-150, 113), words, HORIZONTAL_ALIGNMENT_LEFT, 300, 17, ink)
	_compass.draw_rect(Rect2(-150, 121, 300, 10), Color(0, 0, 0, 0.6))
	_compass.draw_rect(Rect2(-150, 121, 300.0 * clampf(foe.health / foe.most_health, 0.0, 1.0), 10), Color("c94438"))


func _draw_bars() -> void:
	var who := Game.player
	var over := -30.0
	for id: String in _more:
		var one: Array = _more[id]
		_bars.draw_rect(Rect2(-2, over - 2, 304, 20), Color(paper, 0.72))
		_bars.draw_rect(Rect2(0, over, 300.0 * clampf(float((one[1] as Callable).call()), 0.0, 1.0), 16), one[0])
		if (one[2] as Callable).is_valid():
			_bars.draw_string(ThemeDB.fallback_font, Vector2(6, over + 13), str((one[2] as Callable).call()), HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE)
		over -= 24.0
	for bar: Array in [[0, who.health / who.most_health, Color("c94438"), 300.0, 16.0], [26, who.stamina / 100.0, Color("8fb84f"), 240.0, 9.0]]:
		var y: float = bar[0]
		_bars.draw_rect(Rect2(-2, y - 2, float(bar[3]) + 4, float(bar[4]) + 4), Color(paper, 0.72))
		_bars.draw_rect(Rect2(0, y, float(bar[3]) * clampf(bar[1], 0.0, 1.0), bar[4]), bar[2])
		_bars.draw_rect(Rect2(0, y, float(bar[3]) * clampf(bar[1], 0.0, 1.0), float(bar[4]) * 0.4), Color(1, 1, 1, 0.13))
	var clock := "%02d:%02d" % [int(Game.world.hour), int(fmod(Game.world.hour, 1.0) * 60.0)]
	_bars.draw_string_outline(ThemeDB.fallback_font, Vector2(0, 62), clock, HORIZONTAL_ALIGNMENT_LEFT, -1, 17, 5, Color(0, 0, 0, 0.5))
	_bars.draw_string(ThemeDB.fallback_font, Vector2(0, 62), clock, HORIZONTAL_ALIGNMENT_LEFT, -1, 17, Color(ink, 0.9))


func _draw_compass() -> void:
	_draw_target()
	var wide := 300.0
	var way := -Game.player.camera.global_basis.z
	var facing := atan2(way.x, -way.z)
	_compass.draw_rect(Rect2(-wide, 26, wide * 2, 2), Color(ink, 0.35))
	var font := ThemeDB.fallback_font
	for i in 24:
		var x := wrapf(i * TAU / 24.0 - facing, -PI, PI) / 1.4 * wide
		if absf(x) > wide:
			continue
		var fade := 1.0 - absf(x) / wide
		var main := i % 6 == 0
		_compass.draw_line(Vector2(x, 26), Vector2(x, 34 if main else 30), Color(ink, fade), 2.0)
		if main:
			var letter: String = ["N", "E", "S", "O" if Game.data.get("language", "it") == "it" else "W"][i / 6]
			_compass.draw_string_outline(font, Vector2(x - 8, 56), letter, HORIZONTAL_ALIGNMENT_CENTER, 16, 18, 5, Color(0, 0, 0, fade * 0.6))
			_compass.draw_string(font, Vector2(x - 8, 56), letter, HORIZONTAL_ALIGNMENT_CENTER, 16, 18, Color(ink, fade))
	var here := Game.player.global_position
	for mark: Dictionary in marks():
		var to := Vector2(mark.x - here.x, mark.z - here.z)
		var x := wrapf(atan2(to.x, -to.y) - facing, -PI, PI) / 1.4 * wide
		var quest: bool = mark.quest
		if absf(x) > wide:
			if not quest:
				continue
			x = signf(x) * wide
		var colour := accent if quest else Color(ink, 0.75)
		var y := 19.0
		_compass.draw_colored_polygon(PackedVector2Array([Vector2(x, y - 7), Vector2(x + 6, y), Vector2(x, y + 7), Vector2(x - 6, y)]), colour)
		if quest or absf(x) < 24:
			var words := "%s  %d m" % [mark.name, roundi(to.length())]
			_compass.draw_string_outline(font, Vector2(clampf(x, -wide + 60, wide - 60) - 150, 80), words, HORIZONTAL_ALIGNMENT_CENTER, 300, 16, 5, Color(0, 0, 0, 0.6))
			_compass.draw_string(font, Vector2(clampf(x, -wide + 60, wide - 60) - 150, 80), words, HORIZONTAL_ALIGNMENT_CENTER, 300, 16, colour)


## What the compass and the map show: places already seen, and where the open quests lead.
func marks() -> Array:
	var found: Array = []
	for place: Dictionary in Game.world.layout.places:
		if Game.seen.has(place.name):
			found.append({"name": place.name, "x": place.x, "z": place.z, "quest": false})
	for id: String in Game.quests:
		if not Game.quest_active(id):
			continue
		var step := Game.quest_step(id)
		var target: String = step.get("target", "")
		if step.has("place") or step.get("kind", "") == "reach":
			var place := Game.world.place(step.get("place", target))
			if place:
				found.append({"name": place.name, "x": place.x, "z": place.z, "quest": true})
		elif step.get("kind", "") == "talk" and Game.people.has(target):
			var who: Actor = Game.people[target]
			found.append({"name": who.about.get("name", target), "x": who.global_position.x, "z": who.global_position.z, "quest": true})
	return found


func _track() -> void:
	var words := ""
	for id: String in Game.quests:
		if Game.quest_active(id):
			var step := Game.quest_step(id)
			var many := int(step.get("count", 1))
			words += "[right][color=#%s]%s[/color]\n%s%s[/right]\n" % [accent.to_html(false), Game.quest(id).name, step.get("text", ""), "  %d/%d" % [int(Game.quests[id].count), many] if many > 1 else ""]
	_tracker.text = words


## Goes dark, does ``what``, and comes back.
func curtain(what: Callable) -> void:
	var dark := ColorRect.new()
	dark.color = Color(0, 0, 0, 0)
	dark.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(dark)
	Game.player.locked = true
	var fade := create_tween()
	fade.tween_property(dark, "color:a", 1.0, 0.25)
	fade.tween_callback(what)
	fade.tween_interval(0.15)
	fade.tween_callback(func() -> void: Game.player.locked = false)
	fade.tween_property(dark, "color:a", 0.0, 0.45)
	fade.tween_callback(dark.queue_free)


func prompt(words: String) -> void:
	_prompt.text = "[E]  " + words if words else ""


## Something of the game's own drawn over the view, under the windows.
func add_overlay(what: Control) -> void:
	_root.add_child(what)
	_root.move_child(what, 0)


## Whether no window, page or talk covers the view.
func is_clear() -> bool:
	return Game.playing and _open == ""


func toast(words: String, seconds := 3.5) -> void:
	var line := Label.new()
	line.text = words
	line.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	line.add_theme_constant_override("outline_size", 6)
	line.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.65))
	_toasts.add_child(line)
	while _toasts.get_child_count() > 6:
		_toasts.get_child(0).free()
	var fade := create_tween()
	fade.tween_interval(seconds)
	fade.tween_property(line, "modulate:a", 0.0, 0.6)
	fade.tween_callback(line.queue_free)


## Large words at the top: a quest, a place.
func banner(words: String, over := "") -> void:
	for old: Node in _banner.get_children():
		old.free()
	if over:
		var small := Label.new()
		small.text = over.to_upper()
		small.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		small.add_theme_font_size_override("font_size", 15)
		small.add_theme_color_override("font_color", accent)
		small.add_theme_constant_override("outline_size", 6)
		small.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.6))
		_banner.add_child(small)
	var large := _heading(words, 46)
	large.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_banner.add_child(large)
	if _banner_tween:
		_banner_tween.kill()
	_banner_tween = create_tween()
	_banner_tween.tween_property(_banner, "modulate:a", 1.0, 0.4)
	_banner_tween.tween_interval(2.8)
	_banner_tween.tween_property(_banner, "modulate:a", 0.0, 0.8)


## A number that rises from a point of the world.
func number(where: Vector3, words: String) -> void:
	var label := Label3D.new()
	label.text = words
	label.font_size = 64
	label.fixed_size = true
	label.pixel_size = 0.0009
	label.outline_size = 14
	label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	label.no_depth_test = true
	label.modulate = Color(1.0, 0.86, 0.45)
	Game.world.add_child(label)
	label.global_position = where
	var rise := label.create_tween()
	rise.tween_property(label, "global_position:y", where.y + 1.0, 0.7)
	rise.parallel().tween_property(label, "modulate:a", 0.0, 0.7).set_ease(Tween.EASE_IN)
	rise.tween_callback(label.queue_free)


# ---------------------------------------------------------------- talking

## A conversation: lines one after the other, then the choices. ``then`` gets the choice's number.
func talk(who: String, lines: Array, choices: Array = [], then := Callable()) -> void:
	_said = {"who": who, "lines": lines, "at": 0, "choices": choices, "then": then}
	Game.player.locked = true
	_show_line()


func _show_line() -> void:
	if _box:
		_box.queue_free()
	_box = PanelContainer.new()
	_box.set_anchors_and_offsets_preset(Control.PRESET_CENTER_BOTTOM)
	_box.offset_left = -430
	_box.offset_right = 430
	_box.offset_top = -230
	_box.offset_bottom = -46
	_box.grow_vertical = Control.GROW_DIRECTION_BEGIN
	_root.add_child(_box)
	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 10)
	_box.add_child(column)
	column.add_child(_heading(_said.who, 24, accent))
	var words := Label.new()
	words.text = str(_said.lines[_said.at])
	words.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	words.custom_minimum_size.x = 800
	words.add_theme_font_size_override("font_size", 22)
	column.add_child(words)
	var last: bool = _said.at >= _said.lines.size() - 1
	if last and not _said.choices.is_empty():
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
		for i in _said.choices.size():
			var key := _button(str(_said.choices[i]), _choose.bind(i))
			column.add_child(key)
			if i == 0:
				key.grab_focus()
	else:
		var hint := Label.new()
		hint.text = "[E]"
		hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
		hint.modulate = Color(accent, 0.9)
		column.add_child(hint)


func _next_line() -> void:
	if _said.at < _said.lines.size() - 1:
		_said.at += 1
		_show_line()
	elif _said.choices.is_empty():
		_choose(0)


func _choose(which: int) -> void:
	_box.queue_free()
	_box = null
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	Game.when(0.1, func() -> void: Game.player.locked = _box != null)
	if _said.then.is_valid():
		_said.then.call(which)


func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo and event.physical_keycode == KEY_F3:
		if _speed:
			_speed.queue_free()
			_speed = null
		else:
			_speed = Label.new()
			_speed.position = Vector2(20, 16)
			_root.add_child(_speed)
		return
	if _box:
		if event.is_action_pressed("use") or event.is_action_pressed("attack") and _said.choices.is_empty():
			if _said.at < _said.lines.size() - 1 or _said.choices.is_empty():
				_next_line()
				get_viewport().set_input_as_handled()
		return
	if not Game.playing:
		return
	if _open == "window":  # the key that opened it closes it too; a moment later, or it would open again
		for action: String in Game.data.get("keys", {}):
			if event.is_action_pressed(action):
				get_tree().create_timer(0.06).timeout.connect(func() -> void:
					if _open == "window":
						resume())
				return
	for pair: Array in [["bag", "bag"], ["map", "map"], ["journal", "journal"], ["pause", "pause"]]:
		if event.is_action_pressed(pair[0]):
			if _open != "":
				resume()
			else:
				show_screen(pair[1])
			get_viewport().set_input_as_handled()
	if event is InputEventKey and event.pressed and not event.echo and _open == "":
		var number_: int = event.physical_keycode - KEY_1
		if number_ >= 0 and number_ < _slots.size():
			var slot: Dictionary = _slots[number_]
			if not slot.has("ready") or float((slot.ready as Callable).call()) >= 1.0:
				(slot.use as Callable).call()
			get_viewport().set_input_as_handled()
	if event.is_action_pressed("save") and _open == "":
		Game.save_game()


# ---------------------------------------------------------------- screens

func close() -> void:
	if _screen:
		_screen.queue_free()
		_screen = null
	_open = ""


func resume() -> void:
	if _open == "window" and _opened == Engine.get_process_frames():
		return  # called at the end of the function that has just filled the window: nobody would ever see it
	close()
	get_tree().paused = false
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _sheet(name_: String, shade := 0.55) -> Control:
	close()
	_open = name_
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	_screen = Control.new()
	_screen.set_anchors_preset(Control.PRESET_FULL_RECT)
	var dark := ColorRect.new()
	dark.color = Color(paper.darkened(0.4), shade)
	dark.set_anchors_preset(Control.PRESET_FULL_RECT)
	_screen.add_child(dark)
	_root.add_child(_screen)
	return _screen


func _middle(sheet: Control, wide: float) -> VBoxContainer:
	var centre := CenterContainer.new()
	centre.set_anchors_preset(Control.PRESET_FULL_RECT)
	sheet.add_child(centre)
	var panel := PanelContainer.new()
	panel.custom_minimum_size.x = wide
	centre.add_child(panel)
	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 12)
	panel.add_child(column)
	return column


## A window of your own, with the game stopped behind it: a character sheet, a forge, a shop. Returns
## its column; fill it with note() and row(). Esc closes it, or Game.hud.resume().
##   var column := Game.hud.window("Fucina")
##   Game.hud.note(column, "Successo: 66%")
##   Game.hud.row(column, "Incanta", func() -> void: enchant())
func window(title: String, wide := 620.0) -> VBoxContainer:
	get_tree().paused = true
	_opened = Engine.get_process_frames()
	var column := _middle(_sheet("window"), wide)
	column.add_child(_heading(title, 30, accent))
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(wide - 44.0, 480)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	column.add_child(scroll)
	var inside := VBoxContainer.new()
	inside.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	inside.add_theme_constant_override("separation", 8)
	scroll.add_child(inside)
	return inside


func note(column: VBoxContainer, words: String, colour := Color.TRANSPARENT) -> Label:
	var made := _plain(words)
	if colour.a > 0.0:
		made.add_theme_color_override("font_color", colour)
	column.add_child(made)
	return made


func row(column: VBoxContainer, words: String, what: Callable, enabled := true) -> Button:
	var made := _button(words, what)
	made.disabled = not enabled
	column.add_child(made)
	return made


func show_title() -> void:
	var sheet := _sheet("title", 0.0)
	var shade := TextureRect.new()
	var fade := GradientTexture2D.new()
	fade.gradient = Gradient.new()
	fade.gradient.colors = PackedColorArray([Color(paper, 0.92), Color(paper, 0.0)])
	fade.fill_to = Vector2(0.75, 0)
	shade.texture = fade
	shade.set_anchors_preset(Control.PRESET_FULL_RECT)
	sheet.add_child(shade)
	var column := VBoxContainer.new()
	column.set_anchors_preset(Control.PRESET_LEFT_WIDE)
	column.offset_left = 110
	column.offset_right = 560
	column.alignment = BoxContainer.ALIGNMENT_CENTER
	column.add_theme_constant_override("separation", 12)
	sheet.add_child(column)
	column.add_child(_heading(Game.data.get("title", "Game"), 72))
	var under := Label.new()
	under.text = Game.data.get("subtitle", "")
	under.add_theme_color_override("font_color", accent)
	column.add_child(under)
	var gap := Control.new()
	gap.custom_minimum_size.y = 34
	column.add_child(gap)
	if Game.can_continue():
		column.add_child(_button(Game.text("continue"), Game.load_game))
	var start := _button(Game.text("play"), Game.start_new)
	column.add_child(start)
	column.add_child(_button(Game.text("options"), func() -> void: show_options(show_title)))
	column.add_child(_button(Game.text("quit"), func() -> void: get_tree().quit()))
	start.grab_focus()
	var keys := Label.new()
	keys.text = Game.text("keys")
	keys.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_WIDE)
	keys.offset_left = 110
	keys.offset_top = -54
	keys.add_theme_font_size_override("font_size", 14)
	keys.modulate.a = 0.75
	sheet.add_child(keys)


func show_screen(what: String) -> void:
	get_tree().paused = true
	if what == "map":
		_show_map()
		return
	var column := _middle(_sheet(what), 620)
	match what:
		"pause":
			column.add_child(_heading(Game.data.get("title", ""), 34, accent))
			column.add_child(_button(Game.text("resume"), resume))
			column.add_child(_button(Game.text("bag"), func() -> void: show_screen("bag")))
			column.add_child(_button(Game.text("quests"), func() -> void: show_screen("journal")))
			column.add_child(_button(Game.text("map"), func() -> void: show_screen("map")))
			column.add_child(_button(Game.text("options"), func() -> void: show_options(func() -> void: show_screen("pause"))))
			column.add_child(_button(Game.text("title"), func() -> void:
				Game.save_game()
				get_tree().paused = false
				get_tree().reload_current_scene()
				Game.hud.queue_free()
				if Game.rules:
					Game.rules.queue_free()
				Game.playing = false))
		"bag":
			column.add_child(_heading(Game.text("bag"), 30, accent))
			if Game.items.is_empty():
				column.add_child(_plain(Game.text("empty")))
			for id: String in Game.items:
				var about: Dictionary = Game.data.get("items", {}).get(id, {})
				var kind: String = about.get("kind", "")
				var words := "%s   ×%d" % [Game.item_name(id), Game.count(id)]
				if id == Game.player.weapon:
					words = "◆ " + words
				elif kind in ["food", "weapon"]:
					words += "    (%s)" % Game.text("eat" if kind == "food" else "equip")
				var row := _button(words, func() -> void:
					Game.use_item(id)
					show_screen("bag"))
				row.tooltip_text = about.get("text", "")
				column.add_child(row)
				if about.has("text"):
					var note := _plain(about.text)
					note.modulate.a = 0.65
					note.add_theme_font_size_override("font_size", 15)
					column.add_child(note)
		"journal":
			column.add_child(_heading(Game.text("quests"), 30, accent))
			if Game.quests.is_empty():
				column.add_child(_plain(Game.text("empty")))
			for id: String in Game.quests:
				var title := _heading(("✓ " if Game.quest_done(id) else "") + str(Game.quest(id).name), 22)
				column.add_child(title)
				var note := _plain(Game.quest(id).get("text", "") if Game.quest_done(id) else Game.quest_step(id).get("text", ""))
				note.modulate.a = 0.75
				column.add_child(note)


func _plain(words: String) -> Label:
	var made := Label.new()
	made.text = words
	made.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	made.custom_minimum_size.x = 540
	return made


func _show_map() -> void:
	var sheet := _sheet("map", 0.8)
	var chart := TextureRect.new()
	chart.texture = load("res://world/map.png")
	chart.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	chart.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	chart.set_anchors_preset(Control.PRESET_CENTER)
	var side := 820.0
	chart.offset_left = -side / 2
	chart.offset_right = side / 2
	chart.offset_top = -side / 2
	chart.offset_bottom = side / 2
	sheet.add_child(chart)
	chart.draw.connect(func() -> void:
		var scale_ := side / (Game.world.half * 2.0)
		var font := ThemeDB.fallback_font
		chart.draw_rect(Rect2(0, 0, side, side), accent, false, 2.0)
		for mark: Dictionary in marks():
			var at := Vector2(mark.x + Game.world.half, mark.z + Game.world.half) * scale_
			var colour := accent if mark.quest else Color.WHITE
			chart.draw_circle(at, 6.0, Color(0, 0, 0, 0.7))
			chart.draw_circle(at, 4.0, colour)
			chart.draw_string_outline(font, at + Vector2(10, 6), mark.name, HORIZONTAL_ALIGNMENT_LEFT, -1, 17, 6, Color(0, 0, 0, 0.75))
			chart.draw_string(font, at + Vector2(10, 6), mark.name, HORIZONTAL_ALIGNMENT_LEFT, -1, 17, colour)
		var me := Game.player.global_position
		var spot := Vector2(me.x + Game.world.half, me.z + Game.world.half) * scale_
		var way := -Game.player.camera.global_basis.z
		var ahead := Vector2(way.x, way.z).normalized()
		var beside := ahead.orthogonal()
		chart.draw_colored_polygon(PackedVector2Array([spot + ahead * 13, spot - ahead * 8 + beside * 8, spot - ahead * 3, spot - ahead * 8 - beside * 8]), Color("ff5a3c")))


func show_options(back: Callable) -> void:
	var column := _middle(_sheet("options"), 560)
	column.add_child(_heading(Game.text("options"), 30, accent))
	column.add_child(_button("%s:  %s" % [Game.text("quality"), Game.text(Game.settings.quality)], func() -> void:
		Game.settings.quality = LEVELS[(LEVELS.find(Game.settings.quality) + 1) % 4]
		Game.settings.chosen = true
		Game.apply_settings()
		show_options(back)))
	column.add_child(_button("%s:  %s" % [Game.text("fullscreen"), Game.text("on" if Game.settings.fullscreen else "off")], func() -> void:
		Game.settings.fullscreen = not Game.settings.fullscreen
		Game.apply_settings()
		show_options(back)))
	for bar: Array in [["volume", 0.0, 1.0], ["mouse", 0.2, 3.0]]:
		column.add_child(_plain(Game.text(bar[0])))
		var slide := HSlider.new()
		slide.min_value = bar[1]
		slide.max_value = bar[2]
		slide.step = 0.05
		slide.value = Game.settings[bar[0]]
		slide.value_changed.connect(func(v: float) -> void:
			Game.settings[bar[0]] = v
			Game.apply_settings())
		column.add_child(slide)
	column.add_child(_button(Game.text("back"), back))


func show_death() -> void:
	var column := _middle(_sheet("dead", 0.7), 460)
	column.add_child(_heading(Game.text("dead"), 40, Color("d6503f")))
	column.add_child(_button(Game.text("again"), func() -> void:
		Game.player.revive()
		resume()))
	column.add_child(_button(Game.text("quit"), func() -> void: get_tree().quit()))


func show_ending() -> void:
	get_tree().paused = true
	var about: Dictionary = Game.data.get("ending", {})
	var column := _middle(_sheet("end", 0.75), 720)
	column.add_child(_heading(about.get("title", Game.text("the_end")), 46, accent))
	column.add_child(_plain(about.get("text", "")))
	column.add_child(_button(Game.text("resume"), resume))
	column.add_child(_button(Game.text("quit"), func() -> void: get_tree().quit()))
