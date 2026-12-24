# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: what the agent reads about making a game, one topic at a time."""

START = """\
How a game is made here (the engine is Godot 4.8, the language is GDScript):
1. new: makes the project. kind "open_world" is already a whole playable 3D game: a large island or
   land with forests, villages, castles, roads, day and night, weather, animated characters, sword
   fights, talking, quests, bag, map, menus, sound and saving. You turn it into the user's game by
   rewriting two files, world.json (the land) and game.json (who, what, which quests), and by adding
   rules in game/game.gd. kind "blank" is an empty Godot project, for any other sort of game: 2D,
   racing, puzzle, space. There you write scenes and scripts yourself; library models (action find) are
   copied in when a script or a scene names their "load" path.
2. Read the guides you need: style (first: how the game is to look, and where its models come from),
   world, game, rules, models, test; shooter for any game with firearms.
3. Write world.json and game.json, whole, with edit_file's content: the samples may be
   replaced that way once; after that change them piece by piece. Keep the names of places the same in both.
4. check: builds the world, imports everything and runs the game. Fix what it reports.
5. look: photographs places and moments. Open the sheet with view_image and judge it as a player
   would: is it what the user asked for, is anything floating, buried, empty or too dark?
6. Improve and repeat: better places, own models, more quests. A good game takes several rounds.
7. review: someone else compares the game with everything the user wrote, point by point. Repair what is
   missing or different: a knight is not the girl that was asked for, whatever game.json calls it.
8. export: the same review, then the program to start with a double click, for Linux and Windows.
Do not write a game as a Python script, and do not rewrite the engine kit (kit/, shaders/) unless a
change is really needed there: then read the file first and change little.
Invent: titles, people with something to say, places with a reason to be there, quests with a twist.
Write every text the player reads in the user's language, and keep talking to the user in it: these
guides are in English only because the engine is."""

STYLE = """\
How the game looks is your choice, made from what the user asks: decide it before writing files.
"painted" (nothing to write): bright, rounded, friendly. Tales, party games, games for children.
"realistic": put "style": "realistic" in world.json. Houses, castles, trees, rocks and tents get plaster,
  stone, wood and tiles with relief, light and meadows lose their toy colours, and steel weapons take the
  place of the rounded ones, by themselves: the names in your files stay the same. Asked for something
  dark, gritty, military, historical, horror, science fiction, simulation or "with good graphics": this.
People for it are in the pack "people" (find "people"): knight, guard, barbarian, mage, rogue,
  rogue_hooded, villager_man, villager_woman, elder, undead, soldier, soldier_woman, operative and
  operative_red (closed helmets, armour of the future), civilian_man, civilian_woman. They have real
  proportions and the same animations and "hold" names as the adventurers, who turn into them by
  themselves in a realistic world. A hand can hold a model of the library too, for who has not the thing
  among its own: "hold": ["adventurers/sword_1handed"]. Besides: soldiers and civilians hold Rifle, Pistol, Knife. The pack
  "scifi" goes with them: robot (its own animations), war_machine, truck, train, containers, crates,
  barriers, lights, walls. If find shows neither pack, they are not installed: say to the user, once, that
  "Giochi: modelli realistici" in Creative Studio, Applications, adds them, and go on with what there is.
Never mix the two styles in one view: nothing looks poorer than a toy beside a real thing.
Choosing a model, every time:
1. find with "show": true makes a picture of what was found: open it with view_image and judge it as the
   player will. Does it say what the thing is? Is it of this world and this style? If not, leave it.
2. Poly Haven (find with "source": "polyhaven", then add) has photographed things and grounds, for
   "realistic" only.
3. Nothing fits: make it yourself with action model (guide models). What the player looks at most (the
   weapon in hand, the ship, the monster of the title) deserves a model of its own.
4. Look at the picture of what you made, and make it again when it is a pile of boxes. Then see it in its
   place, with look, beside the rest."""

WORLD = """\
world.json, the land. The same file always makes the same world. Metres; x grows east, z grows south,
[0, 0] is the middle; the sea is at height 0.
{
 "seed": 7,                      another number, another land
 "style": "realistic",           leave out for the painted one (guide style)
 "size_km": 2,                   0.5 to 8. 1 is small, 2 good, 4 large, 8 huge (slower to check)
 "terrain": {"coast": "island" or "inland", "hills": 0-200 (18), "mountains": 0-1200 (160),
   "mountain_cover": 0-1 (0.35), "water_cover": 0-0.9 (0.15), "snow_above": metres (120; -100 for a
   land all white), "dryness": 0-1 (0.1; 0.9 is a desert)},
 "nature": {"forest": 0-1 (0.45),
   "grass": false, or {"low": "#3b5921", "top": "#99bd52", "height": 0.62},
   "species": [...]},            leave out for oaks, birches, pines, bushes, flowers and rocks
 "sky": {"hour": 9, "day_minutes": 24 (0: time stands still), "weather": "clear"},
 "places": [{"name": "Borgo", "kind": "village", "radius": 38, "near": "coast", "props": [...]}],
 "roads": "auto" (all places), or [["A", "B"], ...],   "road_width": 4,
 "start": "Borgo"                or [x, z]
}
Places. kind: village (38), castle (48), camp (13), ruins (20), graveyard (24), landmark (8, with
"asset"), dungeon (12, "rooms": 2-24: an entrance, and rooms and corridors to explore inside), custom (16: only flat ground, everything comes from props). The number is the usual radius.
Where: "at": [x, z], or "near": "coast", "mountains", "forest", "hilltop" (the top of a hill) or the
name of an earlier place, or nothing (the best free spot). "road": false keeps it hidden.
Props, added to any place: {"asset": "dungeon/barrel_large", "at": [x, z] from the place's middle or
[x, up, z], "turn": degrees, "scale": 1, "id": "gate"}. With an id the game's code finds it in
Game.world.props["gate"]. Models face south (+z) at turn 0.
A species: {"assets": ["tree_pine_a"], "per_hectare": 170, "where": "forest", "meadow", "anywhere",
"shore" or "rocky", "height": [low, high] metres, "max_slope": 0.75, "scale": [0.8, 1.25],
"solid": trunk radius (0: walk through), "far": metres it is visible (420), "wind": 0-1}.
Made for this: tree_oak_a/b/c, tree_birch_a/b, tree_pine_a/b/c, tree_autumn, tree_blossom, bush_a/b,
fern, flowers_a/b/c, rock_a/b/c, rock_dry_a/b/c, cactus_a/b, palm_a/b, tree_pine_snow_a/b. Your own models work too (assets/models/x.glb).
Buildings and things: house_a/b/c, castle_tower, castle_wall, keep, well, market_stall, cart, campfire,
tent, fence, lamp_post, hay, woodpile, log_seat, ruin_arch, ruin_wall, ruin_column,
ruin_column_broken, altar, standing_stone. Many more: action find.
Moods: winter: snow_above -100, species of tree_pine_snow, weather snow, grass false. Desert: dryness 0.95,
forest 0, water_cover 0.03, grass false, species of rock_dry and cactus ("where": "anywhere"), palms at the "shore". Autumn: tree_autumn, grass low #6b5a24 top
#c9a544. Haunted: weather fog, hour 20, day_minutes 0, dead trees (halloween/tree_dead_large)."""

GAME = """\
game.json, everything that lives in the world.
{
 "title", "subtitle", "language": "it" or "en" (menus; "texts": {"play": "..."} replaces any label),
 "look": {"accent": "#e0b354", "paper": "#12161d", "ink": "#f4ecdb"},
 "player": {"model": "adventurers/Knight", "hold": ["1H_Sword", "Round_Shield"], "tint", "health": 100,
   "speed": 4.2, "jump": 8.4, "camera": "third" or "first", "weapon": "sword", "items": {"sword": 1}},
 "items": {"sword": {"name", "model", "text", "kind": "weapon", "damage": 16, "reach": 2.5,
     "speed": 1.35, "hold": [...], "attacks": ["1H_Melee_Attack_Chop"]},
   "bow": {..., "kind": "weapon", "damage": 14, "hold": ["2H_Crossbow"], "attacks": ["2H_Ranged_Shoot"],
     "shot": {"model": "adventurers/arrow", "speed": 30, "heavy": 0.3}},
   "wand": {..., "attacks": ["Spellcast_Shoot"], "shot": {"colour": "#ff7a2a", "speed": 18, "blast": 2.5}},
   "bread": {"name", "model", "kind": "food", "heal": 25},  "key": {"name", "model"}},
 "characters": {"ada": {"name", "model", "hold": [], "place": "Borgo", "offset": [4, 9], "roam": 5
     (0: stands still), "tint": "#ffd0d0", "lines": ["one of these at a time", "..."],
     "shop": {"bread": 5}}},     sells for "money" (an item's id, "coin" when left out)
 "creatures": {"wolf": {"name", "model": "wolf", "behaviour": "hostile" (hunts), "neutral" (fights
     back), "shy" (runs away) or "calm", "health": 28, "damage": 8, "speed": 5.2, "sight": 18,
     "reach": 1.7, "scale": 1, "drops": {"coin": 0.6 (chance)}, "shot": {...} (it shoots, as above)}},
 "spawns": [{"creature": "wolf", "place": "Colle", "count": 4, "radius": 16, "respawn": seconds (0:
     never again), "when": "night"}],   without a place they appear in the wild around the player
 "companions": ["puppy"],   creatures that stay with the player: they follow everywhere, bark ("voice":
     another sound) when an enemy is near, and fight it if they have "damage"; nobody can hurt them.
     Game.befriend("puppy") and Game.part_from("puppy") do it during the game, and are saved,
 "pickups": [{"item": "coin", "place": "Rovine", "count": 8, "radius": 14}],
 "chests": [{"place": "Rovine", "offset": [0, -6], "items": {"coin": 12}, "needs": "key"}],
 "quests": {"id": {"name", "giver": "ada", "intro": ["lines", "..."], "waiting": ["..."],
     "after": "another quest", "auto": true (starts by itself, instead of a giver),
     "steps": [{"kind": "reach", "target": "Colle"}, {"kind": "kill", "target": "wolf", "count": 3},
       {"kind": "collect", "target": "coin", "count": 5, "give": true (hands them over)},
       {"kind": "talk", "target": "ada", "lines": ["..."]}, {"kind": "custom"}], "reward": {"coin": 30}, "text": "in the journal"}},
 "ending": {"after": "last quest", "title", "text"}
}
In a dungeon, "place" means its rooms: "room": 0 is the first, -1 the last (for a boss or a treasure),
nothing means any. Give each dungeon creatures, a chest in the last room and a reason to go in.
Steps go in order. "collect" counts what is already in the bag, so what was found too early is not
lost. "custom" ends when game/game.gd calls Game.finish_step("the quest's id"), which ends only the
step it is at. A single thing in an exact spot is a pickup with "count": 1 and "offset": [0, 0]; one that a
foe leaves is Game.put_item("id", actor.global_position) in died(actor).
Every step has "text" (what the player must do) and may have "place", which the compass then shows.
People: adventurers/Rogue (a girl with long red hair: the heroine), Knight (helmet closed), Barbarian
(bearded man), Mage (big hat), Rogue_Hooded (face in a hood); skeletons/Skeleton_Warrior, _Mage,
_Rogue, _Minion. Hands: Knight 1H_Sword 2H_Sword Badge_Shield Rectangle_Shield Round_Shield
Spike_Shield; Barbarian 1H_Axe 2H_Axe Barbarian_Round_Shield Mug; Mage 1H_Wand 2H_Staff Spellbook
Spellbook_open; Rogue Knife 1H_Crossbow 2H_Crossbow Throwable. Any hand holds any
model of the library as well: "hold": ["adventurers/sword_1handed"] gives the Rogue a sword; never edit a
.glb for that. "tint" makes the same model someone else.
Animals: dog, puppy, husky, cat, cat_black, horse, horse_white, cow, pig, sheep, ram, deer, fox, wolf,
bear. Monsters: spider, spider_poison (poison green), slime,
slime_blue, slime_red, dragon, dragon_green, dragon_frost (bosses eight metres long: scale 1, with
"shot": {"colour": "#ff7a2a", "speed": 16, "blast": 3} it breathes fire from afar and bites from near). A goblin: a Rogue at scale 0.75 with
"tint": "#8fc46a". Damage and health: a hit of 16 fells a creature of 45 in
three; the player has 100. A boss: scale 1.8, health 300, damage 22, one spawn with count 1.
Things for items: adventurers/sword_1handed, sword_2handed, dagger, axe_1handed, axe_2handed, staff, wand,
crossbow_1handed, crossbow_2handed, spellbook_closed, shield_round, shield_square, shield_spikes,
shield_badge; dungeon/coin, coin_stack_small, bottle_A_green, bottle_A_brown, bottle_C_green, chest_gold;
furniture/book_single; restaurant/food_burger, food_stew, food_ingredient_steak, food_ingredient_cheese;
and pouch (also what an item without "model" looks like), scroll, scroll_blue, potion_red, potion_blue,
potion_green, crystals_blue, crystals_red, crystals_violet, gem_red, gem_green, ore_iron, ore_gold,
ingots_iron, ingots_gold, pelt, fang, bone, key, ring, herb.
Sounds are made by the kit; assets/sounds/<name>.ogg, .wav or .mp3 replaces one or adds yours, assets/music/* is played."""

RULES = """\
game/game.gd, the rules data cannot say. It starts with "extends Node"; other scripts in game/ are
reached with preload("res://game/x.gd"). Everything you need is on this page: do not read kit/ first.
The engine calls these when they exist: ready(), started(), entered(place_name), died(actor), talk(id)
(return true to handle the talk yourself), quest_started(id), quest_finished(id), used_item(id) (an item
that is neither food nor weapon; it is not taken from the bag), reward(name, amount) (return true for a reward that is no
item, such as "xp": 200), player_died(), loaded(), tick(delta).
Calls you have:
 Game.give("coin", 5)  Game.take("key") -> bool  Game.count("coin")  Game.flag("open", true)
 Game.flag("open")  Game.start_quest(id)  Game.finish_step(id)  Game.quest_active(id)  Game.quest_done(id)
 Game.spawn("wolf", position) -> Actor  Game.put_item("coin", position)  Game.when(2.0, func(): ...)
 Game.say("text")  Game.hud.banner("Large", "small")
 Game.hud.talk("Name", ["line", "line"], ["choice", "choice"], func(i: int) -> void: ...)
 Game.player: health, heal(20), damage(10), wield("sword"), locked, global_position, set_model(name, hold)
 Game.people["ada"] -> Actor.  Actor: id, health, alive, damage(n, from), behaviour, home
 Shot.fire(from, way, {"colour": "#66ccff", "speed": 20, "blast": 3}, damage, true)
 Game.world: hour, weather ("clear" "cloudy" "fog" "rain" "storm" "snow"), is_night(), day_minutes,
   ground(x, z), on_ground(x, z), place("Borgo") -> {name, x, y, z, radius}, free_spot(position, radius),
   put("tent", x, z, turn, size) -> Node3D, room("Cripta", -1) -> position, props["gate"] -> Node3D
 Sfx.play("quest")  or hit, chest, done, discover, deny, pickup, growl, clang, whoosh, magic, level, break,
   roar, coin, click (a second value is where it is heard; a name that does not exist is only silence)
Role-playing games. Two functions of yours decide every blow: strike(amount: float, foe: Actor) -> float
 (the player hits: add level, critical, soulshots) and hurt(amount: float, from: Vector3) -> float (the
 player is hit: subtract armour, spend a shield; 0 is no damage). died(actor) gives experience and loot.
 "player": {"targeting": true} in game.json makes Tab choose a target (ring, name and health on top):
   the attack key then walks up to it and strikes until it falls, and nobody else is hurt.
   Game.player.target -> Actor or null. "level" on a creature shows it over its head.
 Actor: set_tag("Name Lv 12", Color.RED), hold(3.0) (stun, root), hold(8.0, true) (sleep: a blow wakes).
 Game.player.glow(Color("4aa3ff"), 2.0) makes the weapon shine; most_health is yours to change.
 Game.hud.add_bar("mp", Color("4a7fd8"), func() -> float: return mp / most_mp, func() -> String: return "MP")
 Game.hud.set_hotbar([{"name": "Fuoco", "use": func() -> void: ..., "ready": func() -> float: ...}]): keys 1-9
 Your own windows: var c := Game.hud.window("Fucina"); Game.hud.note(c, "text"); Game.hud.row(c, "Incanta",
   func() -> void: ...); it stays open until Esc or the button
   that calls Game.hud.resume(); call window() again to redraw it.
 Keys: "keys": {"sheet": "C"} at the top of game.json, then in tick(): if Input.is_action_just_pressed("sheet"): ...
   Taken: WASD, Space, Shift, Ctrl, E, I, Tab (bag, or target), M, J, F3 (speed), F5, Esc, 1-9 with a hotbar.
 Game.flags is saved with the game: keep level, experience and equipment there, as numbers, texts, lists and
   dictionaries, and read them back in loaded(). Numbers come back as float.
 Put tables (levels, grades, chances, prices) in a file of yours, game/balance.json, and read it with
   JSON.parse_string(FileAccess.get_file_as_string("res://game/balance.json")).
Something usable of your own: a script on a Node3D with prompt() -> String and use(), added to the
group "usable". Example, a gate that opens for a key:
  func ready() -> void:
      var gate := Lever.new()
      Game.world.props["gate"].add_child(gate)
  class Lever extends Node3D:
      func _ready() -> void: add_to_group("usable")
      func prompt() -> String: return "Apri il cancello"
      func use() -> void:
          if Game.take("key"): create_tween().tween_property(get_parent(), "position:y", -6.0, 2.0).as_relative()
          else: Game.say("Serve una chiave")
Indent GDScript with tabs, give variables types. More scripts go in game/. For a whole new system
(ships, magic, building, driving) write it there too, on the same calls."""

SHOOTER = """\
Games with firearms, seen in first person or over the shoulder. The kit does the shooting: do not write it.
An item of kind "weapon" is a firearm when it has "gun"; everything in it may be left out:
 "rifle": {"name": "...", "model": "gun_rifle", "kind": "weapon", "damage": 14, "hold": ["Rifle"],
   "gun": {"rate": 9 (shots a second), "auto": true, "magazine": 30, "ammo": "bullets" (an item; without
     it never runs out), "reload": 1.6, "spread": 0.7 (degrees), "recoil": 0.5, "range": 140,
     "falloff": 60 (metres before damage drops), "critical": 2 (times, on the head), "zoom": 45,
     "pellets": 1 (9 for a shotgun), "colour": "#ffd27a", "sound": "shot" or "laser"}}
With "shot" too ({"colour", "speed", "blast"}) it launches something that flies: rockets, plasma.
Mouse: fire, right button aims, wheel changes weapon (first person). R reloads. Sight, ammunition, tracers,
sparks, recoil, hit marks and head shots are there already.
Models: gun_rifle, gun_shotgun, gun_sniper, gun_pistol, gun_launcher, and for the future gun_blaster,
gun_laser_pistol; ammo_box, medikit. Your own: front to -Y, grip at the origin, real size (a rifle 0.9 m).
"player": {"camera": "first", "model": "people/soldier", "hold": ["Rifle"], "weapon": "rifle",
  "items": {"rifle": 1, "bullets": 120}}.
Enemies that shoot are creatures with "shot": {"colour": "#ff4a3a", "speed": 60, "size": 0.05},
"reach": 18, "sight": 30, "hold": ["Rifle"].
Your rules: strike(amount, foe) and hurt(amount, from) as in role-playing games; inside strike,
Game.player.gun.critical is true for a head shot. Everything is read at each shot, so loot with random
qualities is only data: Game.data.items["rifle_2"] = {...}; Game.give("rifle_2"); Game.player.wield("rifle_2").
Game.player.gun: left(), spare(), reload(), aiming. Shields, classes, supers and waves are yours, in game/."""

MODELS = """\
Models. First look in the library: action find. When nothing fits, action model runs a Blender script
(bpy 5.3) and puts the result in assets/models/<name>.glb, with a picture from three sides. Metres, Z
is up, the front faces -Y, the feet are at z = 0. `kit` is ready, and so is all of bpy:
  kit.box((w, d, h), (x, y, z of the base centre), "#colour", bevel=0.04, turn=0)
  kit.cylinder(radius, height, (x, y, z of the base), "#c", top=None (0: a cone), sides=10)
  kit.ball(size or (w, d, h), (x, y, z of the centre), "#c", detail=2, rough=0, smooth=True)
  kit.beam(from, to, width, "#c", sides=4, taper=1)      posts, branches, handles
  kit.lathe([(radius, height), ...], at, "#c", sides=16)  a profile turned round: vases, cups, columns
  kit.solid(points, faces, "#c")   kit.gable(width, depth, height, at, "#c")   a tiled roof
  kit.material("name", rough=0.85, metal=0, glow="#ffb347", glow_strength=3)   pass it as mat=
  kit.window(at, w, h, turn=0, lit=True)   kit.door(at, w, h, turn=0)
  kit.house(width, depth, floors, seed=1, walls="#", timber="#", roof="#", stone="#")
  kit.tower(radius, height, stone="#", roof="#" or None)   kit.wall(length, height, thick)
  kit.tree(seed, height, kind="oak", "birch", "pine" or "bush", leaves="#", shade="#", bark="#")
  kit.palm(seed, height)   kit.cactus(seed, height)   kit.rock(seed, (w, d, h), "#c", moss="#" or None)   kit.fern(seed, size)   kit.flowers(seed, "#c")
  kit.quadruped(length=1.5, height=1.1, bulk=0.5, neck=0.55, head=0.38, tail=0.3, colour="#", belly="#",
     legs="#", horns=None, "antlers", "curved" or "small", ears=0.16, floppy=False, round_ears=False,
     snout=0.6, muzzle=0.17 (0.1 pointed, 0.24 blunt), waist=0.88 (0.6 lean, 1 round), brush=0 (1: a fox's
     tail), hooves=False, mane="#", patches="#", woolly=0)   one smooth skin, a skeleton and Idle, Walk, Run,
     Attack, Death: any four-legged creature, use it as a creature's model
  kit.flesh([[((x, y, z), radius), (point, radius), ...], ...], "#")   one smooth skin over chains of round
     parts that melt together: bodies, fruit, blobs, odd plants
  kit.photo("metal_worn", size=metres, colour="#5c6244")   a surface with relief, shine and wear, as mat=. It
     keeps its own colours without colour=. Names: brick stone_blocks cobblestone rock_face concrete plaster
     marble ceramic_tiles roof_tiles thatch asphalt gravel wood_planks wood_fine bark metal_brushed metal_worn
     rust paint chainmail leather fabric fur hair skin scales; or a texture you added, by its folder
     ("assets/textures/rusty_metal"). kit.surfaces() lists them all.
  kit.realistic()   first line of a script for a realistic game: from there on every part gets the surface
     that suits its colour, unless mat= says which
  kit.mix("#a", "#b", 0.5)   kit.move(thing, (x, y, z), turn, scale)   kit.join([parts], "name")
  kit.skeleton({bone: (head, tail, parent)}, body) and kit.animate(rig, "Open", [(frame, {bone:
     {"turn": (x, y, z), "up": m, "back": m}})]) for a creature or a machine of your own
A script: build parts, end with  model = [kit.join(parts, "name")]  (a list; leave it out to take
everything). A windmill:
  parts = [kit.cylinder(2.6, 8, (0, 0, 0), "#e4d9c0", top=1.9, sides=10), kit.cylinder(2.3, 2, (0, 0, 8), "#8a4a35", top=0.2, sides=10)]
  for k in range(4):
      import math; a = k * math.pi / 2 + 0.4
      parts.append(kit.beam((0, -2.4, 8), (math.cos(a) * 5, -2.4, 8 + math.sin(a) * 5), 0.35, "#6a472c"))
  parts.append(kit.door((0, -2.55, 0)))
  model = [kit.join(parts, "windmill")]
For a painted game chunky shapes, bevels and few clear colours match the library; for a realistic one real
sizes, thin edges, many small parts (bolts, seams, handles, vents) and kit.photo surfaces. Under 10,000 triangles for a building,
1,500 for a thing. People: use the library's, with tint, scale and other things in their hands; do
not try to sculpt faces. Use the model by its path: "assets/models/windmill.glb".
Photographed materials, CC0, from Poly Haven: find with source "polyhaven", then add. With "ground":
"grass", "forest", "dirt", "rock", "sand" or "snow" a texture becomes the world's ground: choose it to
make a realistic land. Its models are realistic too: do not mix them with the library's toy style."""

TEST = """\
check runs the game without pictures: fast. look takes pictures: slower, so ask for the 2 to 6 that
matter. Both take steps, done in order, in the open world:
 {"do": "shot", "name": "a", "at": "Borgo" or [x, z] or a character's id, "from": 40 metres away,
  "up": 14 metres high, "turn": 0-360 where from (0: south), "hour": 18, "weather": "fog"}
 {"do": "shot", "name": "b", "view": "player"}        what the player sees, with the interface
 {"do": "goto", "at": "Borgo"}   {"do": "look", "turn": 90, "pitch": -10}
 {"do": "hold", "keys": ["forward", "run"], "seconds": 3}
 {"do": "press", "key": "attack"}   also jump, dodge, use, block, save
 {"do": "talk", "to": "ada", "choice": 0}   the whole conversation, up to that choice; says its lines
 {"do": "screen", "what": "bag"}   or journal, map, pause
 {"do": "wait", "seconds": 2}
 {"do": "call", "code": "Game.start_quest(\\"vento\\")"}   an expression, whose value is reported, or
   several lines of GDScript, with return for what to report
 {"do": "model", "name": "m", "asset": "house_a", "animation": "Run",
  "hold": ["1H_Sword"]}   hold: a person as the game shows it, with only that in its hands
Photograph every window and every effect you made: open it with call, then a shot with "view": "player".
Rules that count right can still show nothing, or a wrong word.
A quest can be tried from start to end, and should be: talk to its giver, goto, press attack, talk
again, call Game.quests.
In a blank project the steps are shot (what the player sees), hold, press, click {"at": [x, y]}, wait,
call (with `scene`, the main scene) and model.
Without steps, look photographs the first places and what the player sees at the start.
Errors come with file and line. Frames per second cannot be measured here (no graphics card is used);
draw_calls under 3000 and triangles under 4 million run well on a common card."""

TOPICS = {
    "start": START,
    "style": STYLE,
    "world": WORLD,
    "game": GAME,
    "rules": RULES,
    "shooter": SHOOTER,
    "models": MODELS,
    "test": TEST,
}
