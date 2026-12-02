extends Node3D

const MANIFEST_PATH := "res://building_preview_manifest.json"
const VIEWPORT_SIZE := Vector2i(1600, 1000)

var _manifest: Dictionary
var _runtime_entities: Array[Dictionary] = []
var _runtime_unsupported: Array[Dictionary] = []
var _topdown_position := Vector3.ZERO
var _topdown_basis := Basis.IDENTITY
var _topdown_size := 0.0


func _ready() -> void:
	var file := FileAccess.open(MANIFEST_PATH, FileAccess.READ)
	if file == null:
		_fail("preview manifest missing")
		return
	var parsed: Variant = JSON.parse_string(file.get_as_text())
	if not parsed is Dictionary:
		_fail("preview manifest is invalid")
		return
	_manifest = parsed
	DisplayServer.window_set_size(VIEWPORT_SIZE)

	_add_lighting()
	var vmf := load("res://addons/godotvmf/src/vmf_node.gd").new() as VMFNode
	vmf.vmf = str(_manifest["map_path"])
	vmf.is_runtime = true
	vmf.save_geometry = false
	vmf.save_collision = false
	vmf.double_sided_shadow_cast = true
	add_child(vmf)
	await vmf.import_map()
	await get_tree().process_frame
	if vmf.geometry == null or vmf.vmf_structure == null:
		_fail("GodotVMF did not import map geometry")
		return

	_instance_buildings(vmf)
	_add_scenario_overlays()
	var bounds := _scene_bounds()
	if bounds.size.length_squared() < 0.000001:
		_fail("no renderable map or building geometry was found")
		return
	var center := bounds.position + bounds.size * 0.5
	var camera := Camera3D.new()
	camera.name = "PreviewCamera"
	camera.far = 5000.0
	add_child(camera)
	camera.current = true

	var viewport := get_viewport().get_visible_rect().size
	var aspect := float(viewport.x) / maxf(1.0, float(viewport.y))
	var horizontal_span := maxf(bounds.size.x, 1.0)
	var vertical_span := maxf(bounds.size.z, 1.0)
	var height_span := maxf(bounds.size.y, 1.0)
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = maxf(
		maxf(vertical_span * 1.14, horizontal_span / aspect * 1.14),
		height_span * 1.8
	)
	camera.global_position = center + Vector3.UP * maxf(camera.size * 1.7, 40.0)
	camera.look_at(center, Vector3(0.0, 0.0, -1.0))
	_topdown_position = camera.global_position
	_topdown_basis = camera.global_transform.basis
	_topdown_size = camera.size
	await _save_capture(str(_manifest["topdown_path"]), "topdown")

	camera.projection = Camera3D.PROJECTION_PERSPECTIVE
	camera.fov = 52.0
	var view_direction := Vector3(0.92, 0.95, 0.72).normalized()
	var scenario_visualization: Dictionary = _manifest.get("scenario_visualization", {})
	if scenario_visualization.is_empty():
		var distance := maxf(horizontal_span, vertical_span) * 1.32
		camera.global_position = center + view_direction * distance
		camera.look_at(center, Vector3.UP)
	else:
		var focus_hu: Array = scenario_visualization.get("perspective_focus_center_hu", [0.0, 0.0])
		var focus := _source_to_godot(focus_hu, 0.0)
		var focus_span_hu: Array = scenario_visualization.get("perspective_focus_span_hu", [2800.0, 2800.0])
		var world_span := maxf(float(focus_span_hu[0]), float(focus_span_hu[1])) * _godot_scale()
		var distance := world_span / (2.0 * tan(deg_to_rad(camera.fov * 0.5))) * 1.35
		camera.global_position = focus + view_direction * maxf(distance, 12.0)
		camera.look_at(focus, Vector3.UP)
	await _save_capture(str(_manifest["perspective_path"]), "perspective")

	_write_result(bounds, center, camera)
	print(
		"BUILDING_PREVIEW_COMPLETE rendered=%d unsupported=%d wayland=%s"
		% [_runtime_entities.size(), _runtime_unsupported.size(), DisplayServer.get_name()]
	)
	get_tree().quit(0)


func _add_lighting() -> void:
	var environment_node := WorldEnvironment.new()
	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color(0.035, 0.05, 0.07, 1.0)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color(0.78, 0.80, 0.86, 1.0)
	environment.ambient_light_energy = 0.85
	environment_node.environment = environment
	add_child(environment_node)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-48.0, 32.0, 0.0)
	sun.light_energy = 1.6
	sun.shadow_enabled = true
	add_child(sun)


func _godot_scale() -> float:
	var transform: Dictionary = _manifest.get("world_to_godot", {})
	return float(transform.get("scale", 0.02))


func _source_to_godot(point_hu: Array, lift: float) -> Vector3:
	return Vector3(float(point_hu[0]) * _godot_scale(), lift, -float(point_hu[1]) * _godot_scale())


func _overlay_material(color: Color) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	material.albedo_color = color
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	material.no_depth_test = true
	return material


func _add_polygon_fill(node_name: String, points_hu: Array, color: Color, lift: float) -> void:
	if points_hu.size() < 3:
		return
	var mesh := ImmediateMesh.new()
	mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLES, _overlay_material(color))
	var first := _source_to_godot(points_hu[0], lift)
	for index in range(1, points_hu.size() - 1):
		mesh.surface_add_vertex(first)
		mesh.surface_add_vertex(_source_to_godot(points_hu[index], lift))
		mesh.surface_add_vertex(_source_to_godot(points_hu[index + 1], lift))
	mesh.surface_end()
	var instance := MeshInstance3D.new()
	instance.name = node_name
	instance.mesh = mesh
	add_child(instance)


func _add_polygon_outline(node_name: String, points_hu: Array, color: Color, lift: float) -> void:
	if points_hu.size() < 2:
		return
	var mesh := ImmediateMesh.new()
	mesh.surface_begin(Mesh.PRIMITIVE_LINES, _overlay_material(color))
	for index in range(points_hu.size()):
		mesh.surface_add_vertex(_source_to_godot(points_hu[index], lift))
		mesh.surface_add_vertex(_source_to_godot(points_hu[(index + 1) % points_hu.size()], lift))
	mesh.surface_end()
	var instance := MeshInstance3D.new()
	instance.name = node_name
	instance.mesh = mesh
	add_child(instance)


func _add_scenario_label(text: String, point_hu: Array, color: Color) -> void:
	var label := Label3D.new()
	label.text = text
	label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	label.no_depth_test = true
	label.font_size = 42
	label.pixel_size = 0.01
	label.modulate = color
	label.outline_size = 6
	label.outline_modulate = Color(0.035, 0.05, 0.07, 1.0)
	label.position = _source_to_godot(point_hu, 0.75)
	add_child(label)


func _add_scenario_overlays() -> void:
	var visualization: Dictionary = _manifest.get("scenario_visualization", {})
	if visualization.is_empty():
		return
	var candidate: Array = visualization.get("candidate_region_hu", [])
	if candidate.size() >= 3:
		_add_polygon_fill("RadarCandidateOverlay", candidate, Color(1.0, 0.58, 0.08, 0.18), 0.06)
		_add_polygon_outline("RadarCandidateBoundary", candidate, Color(1.0, 0.66, 0.12, 0.96), 0.20)
		_add_scenario_label(
			str(visualization.get("candidate_label", "RADAR CANDIDATE - LEGALITY UNVERIFIED")),
			[0.0, 520.0],
			Color(1.0, 0.76, 0.24, 1.0)
		)
	var segment: Array = visualization.get("pre_obstruction_segment_hu", [])
	if segment.size() == 2:
		_add_polygon_outline("PlannedRouteSegment", segment, Color(0.10, 0.94, 0.93, 1.0), 0.24)
		_add_scenario_label(
			str(visualization.get("planned_route_label", "PLANNED NAV INTENT - NOT OBSERVED")),
			[0.0, -500.0],
			Color(0.48, 1.0, 0.98, 1.0)
		)
	var bypass_regions: Array = visualization.get("exterior_bypass_regions", [])
	for region: Dictionary in bypass_regions:
		var points: Array = region.get("coordinates_hu", [])
		var region_name := str(region.get("id", "bypass"))
		_add_polygon_fill("BypassFill_" + region_name, points, Color(0.10, 0.78, 0.42, 0.07), 0.04)
		_add_polygon_outline("BypassBoundary_" + region_name, points, Color(0.12, 0.90, 0.50, 0.92), 0.14)


func _instance_buildings(vmf: VMFNode) -> void:
	var model_map: Dictionary = _manifest.get("class_to_model", {})
	for entity: VMFEntity in vmf.vmf_structure.entities:
		var classname := entity.classname.to_lower()
		if not classname.begins_with("emp_building_"):
			continue
		if not model_map.has(classname):
			_runtime_unsupported.append(
				{"classname": classname, "reason": "no supported FGD model mapping"}
			)
			continue

		var model_path := "res://" + str(model_map[classname])
		var packed := ResourceLoader.load(model_path) as PackedScene
		if packed == null:
			_runtime_unsupported.append(
				{"classname": classname, "model": model_path, "reason": "Godot MDL scene failed to load"}
			)
			continue
		var model := packed.instantiate() as Node3D
		if model == null:
			_runtime_unsupported.append(
				{"classname": classname, "model": model_path, "reason": "imported model root is not Node3D"}
			)
			continue

		model.name = entity.data.get("targetname", classname)
		add_child(model)
		var expected_transform: Transform3D = VMFEntityNode.get_entity_transform(entity)
		model.global_transform = expected_transform

		var mesh_stats := _mesh_stats(model)
		var source_origin: Vector3 = entity.origin
		var source_angles: Vector3 = entity.angles
		var actual_basis: Basis = model.global_transform.basis
		var expected_basis: Basis = expected_transform.basis
		var record := {
			"classname": classname,
			"targetname": str(entity.data.get("targetname", "")),
			"model_path": model_path.trim_prefix("res://"),
			"origin_source": [source_origin.x, source_origin.y, source_origin.z],
			"angles_source": [source_angles.x, source_angles.y, source_angles.z],
			"origin_godot": [
				model.global_position.x,
				model.global_position.y,
				model.global_position.z,
			],
			"expected_transform_origin_godot": [
				expected_transform.origin.x,
				expected_transform.origin.y,
				expected_transform.origin.z,
			],
			"position_matches_transform": model.global_position.distance_to(expected_transform.origin) < 0.0001,
			"orientation_matches_transform": (
				actual_basis.x.distance_to(expected_basis.x) < 0.0001
				and actual_basis.y.distance_to(expected_basis.y) < 0.0001
				and actual_basis.z.distance_to(expected_basis.z) < 0.0001
			),
			"basis_godot": [
				[actual_basis.x.x, actual_basis.x.y, actual_basis.x.z],
				[actual_basis.y.x, actual_basis.y.y, actual_basis.y.z],
				[actual_basis.z.x, actual_basis.z.y, actual_basis.z.z],
			],
		"mesh_instances": mesh_stats["mesh_instances"],
		"surfaces": mesh_stats["surfaces"],
		"textured_surfaces": mesh_stats["textured_surfaces"],
		"surface_material_types": mesh_stats["material_types"],
		"texture_paths": mesh_stats["texture_paths"],
		"world_bounds": mesh_stats["world_bounds"],
		}
		_runtime_entities.append(record)
		print("BUILDING_PREVIEW_ENTITY " + JSON.stringify(record))


func _mesh_stats(root: Node) -> Dictionary:
	var count := 0
	var surfaces := 0
	var textured := 0
	var material_types: Array[String] = []
	var texture_paths: Array[String] = []
	var bounds := AABB()
	var has_bounds := false
	var pending: Array[Node] = [root]
	while not pending.is_empty():
		var node: Node = pending.pop_back()
		if node is MeshInstance3D:
			var instance := node as MeshInstance3D
			if instance.mesh != null:
				count += 1
				var mesh_bounds: AABB = instance.global_transform * instance.get_aabb()
				bounds = mesh_bounds if not has_bounds else bounds.merge(mesh_bounds)
				has_bounds = true
				surfaces += instance.mesh.get_surface_count()
				for surface in range(instance.mesh.get_surface_count()):
					var material := instance.get_active_material(surface)
					if material == null:
						material_types.append("null")
						continue
					material_types.append(material.get_class())
					var texture: Variant = null
					if material is BaseMaterial3D:
						texture = (material as BaseMaterial3D).albedo_texture
					elif material is ShaderMaterial:
						texture = (material as ShaderMaterial).get_shader_parameter("albedo_texture")
						if texture == null:
							texture = (material as ShaderMaterial).get_shader_parameter("basetexture")
					if texture is Texture2D:
						textured += 1
						texture_paths.append(texture.resource_path)
		pending.append_array(node.get_children())
	return {
		"mesh_instances": count,
		"surfaces": surfaces,
		"textured_surfaces": textured,
		"material_types": material_types,
		"texture_paths": texture_paths,
		"world_bounds": _aabb_json(bounds) if has_bounds else [],
	}


func _scene_bounds() -> AABB:
	var bounds := AABB()
	var has_bounds := false
	var pending: Array[Node] = [self]
	while not pending.is_empty():
		var node: Node = pending.pop_back()
		if node is MeshInstance3D:
			var instance := node as MeshInstance3D
			if instance.mesh != null:
				var mesh_bounds: AABB = instance.global_transform * instance.get_aabb()
				bounds = mesh_bounds if not has_bounds else bounds.merge(mesh_bounds)
				has_bounds = true
		pending.append_array(node.get_children())
	return bounds if has_bounds else AABB()


func _aabb_json(bounds: AABB) -> Array:
	return [
		[bounds.position.x, bounds.position.y, bounds.position.z],
		[bounds.size.x, bounds.size.y, bounds.size.z],
	]


func _save_capture(path: String, view_name: String) -> void:
	await get_tree().process_frame
	await RenderingServer.frame_post_draw
	var image := get_viewport().get_texture().get_image()
	var error := image.save_png(path)
	if error != OK:
		_fail("%s screenshot failed: %s" % [view_name, error_string(error)])
		return
	print("BUILDING_PREVIEW_CAPTURE view=%s path=%s size=%s" % [view_name, path, image.get_size()])


func _write_result(bounds: AABB, center: Vector3, camera: Camera3D) -> void:
	var metadata: Dictionary = _manifest.get("metadata", {})
	metadata["runtime_entities"] = _runtime_entities
	metadata["unsupported_entities"] = (
		metadata.get("unsupported_entities", []) + _runtime_unsupported
	)
	metadata["rendered_bounds"] = _aabb_json(bounds)
	metadata["camera_runtime"] = {
		"viewport_size": [VIEWPORT_SIZE.x, VIEWPORT_SIZE.y],
		"world_center": [center.x, center.y, center.z],
		"topdown_position": [_topdown_position.x, _topdown_position.y, _topdown_position.z],
		"topdown_basis": [
			[_topdown_basis.x.x, _topdown_basis.x.y, _topdown_basis.x.z],
			[_topdown_basis.y.x, _topdown_basis.y.y, _topdown_basis.y.z],
			[_topdown_basis.z.x, _topdown_basis.z.y, _topdown_basis.z.z],
		],
		"topdown_orthographic_size": _topdown_size,
		"perspective_fov_degrees": camera.fov,
		"perspective_position": [
			camera.global_position.x,
			camera.global_position.y,
			camera.global_position.z,
		],
		"display_server": DisplayServer.get_name(),
	}
	var metadata_file := FileAccess.open(str(_manifest["metadata_path"]), FileAccess.WRITE)
	if metadata_file == null:
		_fail("could not write preview metadata")
		return
	metadata_file.store_string(JSON.stringify(metadata, "\t", true))


func _fail(message: String) -> void:
	push_error("BUILDING_PREVIEW: " + message)
	get_tree().quit(2)
