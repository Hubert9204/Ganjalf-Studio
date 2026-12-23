extends Node
## This game's own rules. Everything here is optional: delete what is not needed, add what is.
## Each function is called by the engine kit when the thing happens; ``Game`` has all the calls.


## The world stands and everyone is in it; the title is showing.
func ready() -> void:
	pass


## A new game begins.
func started() -> void:
	pass


## The player walks into a place of world.json.
func entered(_place_name: String) -> void:
	pass


## A creature died. actor.id is its name in game.json.
func died(_actor: Actor) -> void:
	pass


## Someone is spoken to. Return true to handle the whole conversation here, with Game.hud.talk.
func talk(_id: String) -> bool:
	return false


func quest_started(_id: String) -> void:
	pass


func quest_finished(_id: String) -> void:
	pass


## An item that is neither food nor a weapon is used from the bag.
func used_item(_id: String) -> void:
	pass


## Many times a second while playing.
func tick(_delta: float) -> void:
	pass
