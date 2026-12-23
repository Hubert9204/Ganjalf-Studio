extends Node3D
## The first scene. Change it into any game: for a 2D one make main.tscn's root a Node2D and this
## script ``extends Node2D``.


func _ready() -> void:
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, 35, 0)
	sun.shadow_enabled = true
	add_child(sun)
	var air := WorldEnvironment.new()
	air.environment = Environment.new()
	air.environment.background_mode = Environment.BG_SKY
	air.environment.sky = Sky.new()
	air.environment.sky.sky_material = ProceduralSkyMaterial.new()
	air.environment.tonemap_mode = Environment.TONE_MAPPER_AGX
	add_child(air)
	var eye := Camera3D.new()
	add_child(eye)
	eye.look_at_from_position(Vector3(0, 4, 9), Vector3(0, 1, 0))
	var ground := MeshInstance3D.new()
	ground.mesh = PlaneMesh.new()
	(ground.mesh as PlaneMesh).size = Vector2(40, 40)
	add_child(ground)
