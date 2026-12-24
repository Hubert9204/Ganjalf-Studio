extends Node
## Sound. Every effect is made here at the start, so a game has sound without any file; a file in
## assets/sounds/<name>.ogg (or .wav) replaces the made one, and assets/music/*.ogg plays in turn.
## Sfx.play("hit", position)

const RATE := 22050

var _sounds: Dictionary = {}
var _missing: Dictionary = {}
var _players: Array[AudioStreamPlayer] = []
var _places: Array[AudioStreamPlayer3D] = []
var _wind: AudioStreamPlayer
var _rain: AudioStreamPlayer
var _music: AudioStreamPlayer
var _songs: Array[String] = []
var _next := 0
var _call := 4.0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	for i in 8:
		var one := AudioStreamPlayer.new()
		add_child(one)
		_players.append(one)
		var there := AudioStreamPlayer3D.new()
		there.max_distance = 45.0
		there.unit_size = 5.0
		add_child(there)
		_places.append(there)
	var made := {
		"step_walk": _noise(0.09, 900, 0.16, 26), "step_run": _noise(0.1, 1300, 0.24, 24),
		"splash": _noise(0.35, 2600, 0.25, 8), "whoosh": _sweep_noise(0.22, 0.32),
		"hit": _mix(_noise(0.16, 1500, 0.6, 20), _tone([150.0, 90.0], 0.16, 0.5, 16)), "hurt": _tone([210.0, 130.0], 0.25, 0.4, 9),
		"clang": _tone([1240.0, 1870.0, 2510.0], 0.5, 0.26, 7, true), "fall": _noise(0.4, 420, 0.6, 8),
		"growl": _growl(), "bark": _bark(), "pickup": _notes([880.0, 1318.5], 0.08, 0.22), "eat": _noise(0.2, 1800, 0.25, 10),
		"draw": _tone([1900.0, 2600.0], 0.35, 0.14, 9, true), "deny": _notes([220.0, 185.0], 0.12, 0.25),
		"chest": _mix(_noise(0.5, 500, 0.35, 5), _notes([523.3, 659.3, 784.0], 0.11, 0.2)),
		"quest": _notes([392.0, 523.3, 659.3, 784.0], 0.15, 0.2), "step": _notes([659.3, 784.0], 0.12, 0.2),
		"done": _notes([523.3, 659.3, 784.0, 1046.5, 1318.5], 0.14, 0.22), "discover": _notes([293.7, 440.0, 587.3, 740.0], 0.24, 0.18),
		"break": _mix(_noise(0.45, 3200, 0.4, 9), _tone([1680.0, 2230.0, 3140.0], 0.45, 0.2, 10, true)),
		"magic": _notes([659.3, 987.8, 1318.5, 1975.5], 0.06, 0.18), "level": _notes([392.0, 523.3, 659.3, 784.0, 1046.5], 0.1, 0.24),
		"roar": _mix(_noise(1.1, 420, 0.7, 2.6), _tone([92.0, 61.0], 1.1, 0.5, 2.4)), "coin": _notes([1568.0, 2093.0], 0.05, 0.16),
		"click": _tone([700.0], 0.05, 0.16, 40), "jump": _noise(0.12, 700, 0.16, 18),
		"shot": _mix(_noise(0.32, 2600, 1.0, 17), _tone([170.0, 48.0], 0.3, 0.75, 14)), "laser": _mix(_tone([1500.0, 240.0], 0.2, 0.34, 13), _noise(0.12, 4200, 0.2, 26)),
		"reload": _later(_mix(_noise(0.05, 3400, 0.5, 60), _tone([1150.0], 0.06, 0.12, 60)), 0.12, 0.52), "empty": _noise(0.04, 3600, 0.4, 80),
		"bird": _bird(), "cricket": _cricket(), "owl": _tone([330.0, 310.0], 0.6, 0.16, 4),
	}
	for id: String in made:
		_sounds[id] = made[id]
		for kind: String in ["ogg", "wav"]:
			var path := "res://assets/sounds/%s.%s" % [id, kind]
			if ResourceLoader.exists(path):
				_sounds[id] = load(path)
	_wind = _loop(_noise_loop(4.0, 380), -80.0)
	_rain = _loop(_noise_loop(3.0, 5200), -80.0)
	_music = AudioStreamPlayer.new()
	_music.volume_db = -11.0
	add_child(_music)
	_music.finished.connect(_play_music)
	if DirAccess.dir_exists_absolute("res://assets/music"):
		for file: String in ResourceLoader.list_directory("res://assets/music"):
			if file.get_extension() in ["ogg", "wav", "mp3"]:
				_songs.append("res://assets/music/" + file)
	_play_music()


## Any extra sound in assets/sounds plays by its file name too.
func play(id: String, where := Vector3.INF) -> void:
	if not _sounds.has(id):
		for kind: String in ["ogg", "wav", "mp3"]:
			var path := "res://assets/sounds/%s.%s" % [id, kind]
			if ResourceLoader.exists(path):
				_sounds[id] = load(path)
				break
		if not _sounds.has(id):
			if not _missing.has(id):
				_missing[id] = true
				push_error("Sfx.play(\"%s\"): no such sound, and no assets/sounds/%s.ogg, .wav or .mp3" % [id, id])
			return
	_next = (_next + 1) % 8
	if where == Vector3.INF:
		_players[_next].stream = _sounds[id]
		_players[_next].pitch_scale = randf_range(0.97, 1.03)
		_players[_next].play()
	else:
		_places[_next].stream = _sounds[id]
		_places[_next].global_position = where + Vector3(0, 1, 0)
		_places[_next].pitch_scale = randf_range(0.88, 1.12)
		_places[_next].play()


func music(path: String) -> void:
	_music.stream = load(path)
	_music.play()


func _play_music() -> void:
	if not _songs.is_empty():
		music(_songs[randi() % _songs.size()])


func ambience(wet: float, wind: float, night: bool) -> void:
	_wind.volume_db = linear_to_db(clampf(0.02 + wind * 0.09, 0.0001, 0.35))
	_rain.volume_db = linear_to_db(maxf(wet * 0.22, 0.0001))
	_call -= get_process_delta_time()
	if _call <= 0.0 and wet < 0.3 and Game.player:
		_call = randf_range(2.5, 9.0)
		var a := randf() * TAU
		var spot := Game.player.global_position + Vector3(cos(a), 0.3, sin(a)) * randf_range(8.0, 24.0)
		play(("owl" if randf() < 0.15 else "cricket") if night else "bird", spot)


func _loop(sound: AudioStreamWAV, volume: float) -> AudioStreamPlayer:
	sound.loop_mode = AudioStreamWAV.LOOP_FORWARD
	sound.loop_end = sound.data.size() / 2
	var one := AudioStreamPlayer.new()
	one.stream = sound
	one.volume_db = volume
	add_child(one)
	one.play()
	return one


static func _wav(samples: PackedFloat32Array) -> AudioStreamWAV:
	var bytes := PackedByteArray()
	bytes.resize(samples.size() * 2)
	for i in samples.size():
		bytes.encode_s16(i * 2, int(clampf(samples[i], -1.0, 1.0) * 32000.0))
	var made := AudioStreamWAV.new()
	made.format = AudioStreamWAV.FORMAT_16_BITS
	made.mix_rate = RATE
	made.data = bytes
	return made


static func _samples(sound: AudioStreamWAV) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(sound.data.size() / 2)
	for i in out.size():
		out[i] = sound.data.decode_s16(i * 2) / 32000.0
	return out


static func _mix(a: AudioStreamWAV, b: AudioStreamWAV) -> AudioStreamWAV:
	var x := _samples(a)
	var y := _samples(b)
	if y.size() > x.size():
		x.resize(y.size())
	for i in y.size():
		x[i] += y[i]
	return _wav(x)


## The same sound twice in silence, at two moments: a magazine out, a magazine in.
static func _later(sound: AudioStreamWAV, first: float, second: float) -> AudioStreamWAV:
	var one := _samples(sound)
	var out := PackedFloat32Array()
	out.resize(int(second * RATE) + one.size())
	for start: float in [first, second]:
		for i in one.size():
			out[int(start * RATE) + i] += one[i]
	return _wav(out)


static func _noise(seconds: float, cut: float, loud: float, fall: float) -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int(seconds * RATE))
	var last := 0.0
	var k := 1.0 - exp(-TAU * cut / RATE)
	for i in out.size():
		last += (randf() * 2.0 - 1.0 - last) * k
		var t := float(i) / RATE
		out[i] = last * loud * 2.2 * exp(-t * fall) * minf(t * 400.0, 1.0)
	return _wav(out)


static func _noise_loop(seconds: float, cut: float) -> AudioStreamWAV:
	var n := int(seconds * RATE)
	var fade := RATE / 2
	var raw := PackedFloat32Array()
	raw.resize(n + fade)
	var last := 0.0
	var k := 1.0 - exp(-TAU * cut / RATE)
	for i in raw.size():
		last += (randf() * 2.0 - 1.0 - last) * k
		raw[i] = last
	var out := raw.slice(0, n)
	for i in fade:
		var f := float(i) / fade
		out[i] = raw[i] * f + raw[n + i] * (1.0 - f)
	return _wav(out)


static func _sweep_noise(seconds: float, loud: float) -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int(seconds * RATE))
	var last := 0.0
	for i in out.size():
		var f := float(i) / out.size()
		last += (randf() * 2.0 - 1.0 - last) * (0.08 + 0.3 * sin(f * PI))
		out[i] = last * loud * sin(f * PI)
	return _wav(out)


static func _tone(pitches: Array, seconds: float, loud: float, fall: float, together := false) -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int(seconds * RATE))
	var phase := 0.0
	for i in out.size():
		var t := float(i) / RATE
		var v := 0.0
		if together:
			for p: float in pitches:
				v += sin(TAU * p * t) / pitches.size()
		else:
			phase += lerpf(pitches[0], pitches[-1], t / seconds) / RATE
			v = sin(TAU * phase) + 0.3 * sin(TAU * phase * 2.0)
		out[i] = v * loud * exp(-t * fall) * minf(t * 300.0, 1.0)
	return _wav(out)


static func _notes(pitches: Array, each: float, loud: float) -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int((each * pitches.size() + 0.7) * RATE))
	for n in pitches.size():
		var from := int(n * each * RATE)
		for i in out.size() - from:
			var t := float(i) / RATE
			out[from + i] += (sin(TAU * pitches[n] * t) + 0.35 * sin(TAU * pitches[n] * 2.0 * t)) * loud * exp(-t * 5.5) * minf(t * 200.0, 1.0)
	return _wav(out)


## Two short yaps.
static func _bark() -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int(0.46 * RATE))
	var last := 0.0
	var phase := 0.0
	for i in out.size():
		var t := fmod(float(i) / RATE, 0.23)
		last += (randf() * 2.0 - 1.0 - last) * 0.3
		phase += (620.0 - 1700.0 * t) / RATE
		var loud := minf(t * 160.0, 1.0) * exp(-t * 26.0)
		out[i] = (signf(sin(TAU * phase)) * 0.22 + sin(TAU * phase) * 0.45 + last * 0.5) * loud
	return _wav(out)


static func _growl() -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int(0.6 * RATE))
	var last := 0.0
	for i in out.size():
		var t := float(i) / RATE
		last += (randf() * 2.0 - 1.0 - last) * 0.12
		var saw := fmod(t * (78.0 - t * 30.0), 1.0) * 2.0 - 1.0
		out[i] = (saw * 0.35 + last * 1.1) * 0.5 * sin(t / 0.6 * PI) * (0.7 + 0.3 * sin(TAU * 24.0 * t))
	return _wav(out)


static func _bird() -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int(0.75 * RATE))
	var phase := 0.0
	for i in out.size():
		var t := float(i) / RATE
		var beat := fmod(t, 0.19) / 0.19
		phase += (3100.0 + 900.0 * sin(beat * PI * 2.0) + 250.0 * floorf(t / 0.19)) / RATE
		out[i] = sin(TAU * phase) * 0.13 * maxf(sin(beat * PI * 1.3), 0.0) * (1.0 - t / 0.75)
	return _wav(out)


static func _cricket() -> AudioStreamWAV:
	var out := PackedFloat32Array()
	out.resize(int(0.9 * RATE))
	for i in out.size():
		var t := float(i) / RATE
		out[i] = sin(TAU * 4300.0 * t) * 0.07 * maxf(sin(TAU * 17.0 * t), 0.0) * sin(t / 0.9 * PI)
	return _wav(out)
