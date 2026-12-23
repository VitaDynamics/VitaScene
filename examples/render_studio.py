"""Render the studio's 9.6 s orbit in Blender. See docs/preview.md for the plan overlay."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

params = sys.argv[sys.argv.index("--") + 1 :]
model, output = map(lambda s: Path(s).resolve(), params[:2])
output.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(model))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 12
scene.cycles.max_bounces = 5
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 2
scene.cycles.use_denoising = True
scene.cycles.use_animated_seed = False
scene.render.use_persistent_data = True
scene.render.resolution_x = 900
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.compression = 12
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = -0.28
scene.render.film_transparent = False
devices = bpy.context.preferences.addons["cycles"].preferences
if sys.platform == "darwin":
    devices.compute_device_type = "METAL"
    devices.get_devices()
    if any(d.type == "METAL" for d in devices.devices):
        for d in devices.devices:
            d.use = d.type == "METAL"
        scene.cycles.device = "GPU"
scene.world = bpy.data.worlds.new("Skylight")
scene.world.use_nodes = True
sky = scene.world.node_tree.nodes.get("Background")
sky.inputs[0].default_value = (0.84, 0.91, 1.0, 1)
sky.inputs[1].default_value = 0.56
walls = []
for ob in list(scene.objects):
    if ob.type != "MESH":
        continue
    role = ob.get("role")
    if role in ("wall", "trim", "glass"):
        verts = [(ob.matrix_world @ v.co).z for v in ob.data.vertices]
        walls.append((ob, min(verts), max(verts), ob.location.z, ob.scale.z))
    if role != "glass":
        bev = ob.modifiers.new(name="Edge highlight", type="BEVEL")
        bev.width = 0.009 if role == "wall" else 0.004
        bev.segments = 2
        bev.limit_method = "ANGLE"
        bev.harden_normals = True
    if role == "glass":
        ob.visible_shadow = False
    for slot in ob.material_slots:
        m = slot.material
        if not m or not m.use_nodes:
            continue
        bs = m.node_tree.nodes.get("Principled BSDF")
        if bs and role == "glass":
            bs.inputs["Alpha"].default_value = 0.25
if not walls:
    raise ValueError("Expected the full studio GLB with wall metadata")
bpy.ops.mesh.primitive_plane_add(size=200, location=(4.45, 3.5, -0.124))
backdrop = bpy.context.object
mat = bpy.data.materials.new("Limestone")
mat.use_nodes = True
shader = mat.node_tree.nodes.get("Principled BSDF")
shader.inputs["Base Color"].default_value = (0.52, 0.57, 0.59, 1)
shader.inputs["Roughness"].default_value = 0.88
backdrop.data.materials.append(mat)
center = Vector((4.45, 3.5, 1.44))


def point(ob, direction):
    ob.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


bpy.ops.object.camera_add(location=center + Vector((6.3, -12, 12.5)))
cam = bpy.context.object
point(cam, center - cam.location)
cam.data.type = "ORTHO"
cam.data.ortho_scale = 12.75
scene.camera = cam
bpy.ops.object.light_add(type="AREA", location=(7.5, 2, 11))
area = bpy.context.object
point(area, center - area.location)
area.data.shape = "DISK"
area.data.size = 8
area.data.energy = 650
area.data.color = (0.98, 0.99, 1)
bpy.ops.object.light_add(type="SUN", location=(4, 2, 7))
sun = bpy.context.object
sun.data.angle = math.radians(6)
FPS, N = 20, 192


def ease(t, start, end):
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


def pose(index):
    seconds = (index % N) / FPS
    t = 2 * math.pi * (index % N) / N
    lift = ease(seconds, 0.32, 2.03) - ease(seconds, 2.30, 4.00)
    cut = 0.49 + 2.36 * lift
    # Set rotation explicitly. A look-at quaternion can flip at the vertical pole.
    overhead = ease(seconds, 2.74, 5.0) - ease(seconds, 7.4, 9.60)
    north = ease(seconds, 2.52, 4.84) - ease(seconds, 7.52, 9.60)
    yaw = math.radians(26 + 3.0 * math.sin(t)) * (1 - north)
    tilt = math.radians(47.0 - 2.5 * math.sin(t)) * (1 - overhead)
    cam.rotation_euler = (tilt, 0, yaw)
    offset = Vector((math.sin(yaw)*math.sin(tilt), -math.cos(yaw)*math.sin(tilt), math.cos(tilt)))
    cam.location = Vector((4.45, 3.5, 0.87 + 0.55 * lift)) + 20 * offset
    zoom = ease(seconds, 3.43, 5.00) - ease(seconds, 7.4, 8.94)
    cam.data.ortho_scale = 12.75 - 1.95 * zoom
    return cut, t


for index in list(map(int, params[2:])) or range(N):
    path = output / f"{index:03d}.png"
    if path.exists():
        continue
    cut, t = pose(index)
    # Each studio panel is an axis-aligned box. Keep its base fixed when its top is cut.
    for ob, bottom, top, offset, scale in walls:
        ob.hide_render = cut <= bottom + 0.001
        factor = min(1, max(0.0001, (cut - bottom) / (top - bottom)))
        ob.scale.z = scale * factor
        ob.location.z = bottom + (offset - bottom) * factor
    phase = t + 0.48 * math.sin(t) - 0.43
    azimuth = math.radians(-91 + 61 * math.sin(phase))
    altitude = math.radians(43 + 13 * math.cos(phase))
    point(sun, (-math.cos(azimuth), -math.sin(azimuth), -math.tan(altitude)))
    warm = 0.5 - 0.5 * math.cos(phase)
    sun.data.energy = 3.95 + 0.5 * math.cos(phase)
    sun.data.color = (1, 0.97 - 0.345 * warm, 1.0 - 0.67 * warm)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("Frame", index, cut, flush=True)
