"""V20 Tool implementations — executed locally when Claude calls them."""

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path


def analyze_image(image_path: str) -> str:
    """Read an image file and return its base64-encoded content for vision analysis.

    Args:
        image_path: Path to the input image file.
    """
    path = Path(image_path)
    if not path.exists():
        return json.dumps({"error": f"Image not found: {image_path}"})

    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")

    suffix = path.suffix.lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    media_type = media_types.get(suffix, "image/png")

    return json.dumps({
        "base64": data,
        "media_type": media_type,
        "filename": path.name,
        "size_bytes": path.stat().st_size,
    })


def run_blender(script_path: str, output_dir: str, blender_path: str = "blender") -> str:
    """Execute a Blender Python script headless and return stdout/stderr.

    Args:
        script_path: Path to the Blender Python script to execute.
        output_dir: Working directory for Blender output files.
        blender_path: Path to Blender binary (default: 'blender' on PATH).
    """
    script = Path(script_path)
    if not script.exists():
        return json.dumps({"error": f"Script not found: {script_path}"})

    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        blender_path, "--background", "--python", str(script),
        "--", "--output-dir", output_dir,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=output_dir,
        )
        return json.dumps({
            "returncode": result.returncode,
            "stdout": result.stdout[-5000:] if len(result.stdout) > 5000 else result.stdout,
            "stderr": result.stderr[-3000:] if len(result.stderr) > 3000 else result.stderr,
            "output_dir": output_dir,
        })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Blender timed out after 300 seconds"})
    except FileNotFoundError:
        return json.dumps({"error": f"Blender not found at: {blender_path}"})


def render_views(blend_file: str, output_dir: str, views: int = 4, blender_path: str = "blender") -> str:
    """Render multi-view images of a .blend file for visual inspection.

    Args:
        blend_file: Path to the .blend file to render.
        output_dir: Directory to save rendered images.
        views: Number of views to render (default 4: front, back, left, right).
        blender_path: Path to Blender binary.
    """
    blend = Path(blend_file)
    if not blend.exists():
        return json.dumps({"error": f"Blend file not found: {blend_file}"})

    os.makedirs(output_dir, exist_ok=True)

    # Write a temporary render script
    render_script = f'''
import bpy
import math
import os
import sys

# Clear default scene
bpy.ops.wm.open_mainfile(filepath="{blend.as_posix()}")

output_dir = "{Path(output_dir).as_posix()}"
num_views = {views}

# Find all mesh objects to compute scene bounds
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    print("ERROR: No mesh objects found in scene")
    sys.exit(1)

# Compute scene bounding box
import mathutils
min_co = mathutils.Vector((float("inf"),) * 3)
max_co = mathutils.Vector((float("-inf"),) * 3)
for obj in meshes:
    for corner in obj.bound_box:
        world_co = obj.matrix_world @ mathutils.Vector(corner)
        min_co = mathutils.Vector((min(min_co[i], world_co[i]) for i in range(3)))
        max_co = mathutils.Vector((max(max_co[i], world_co[i]) for i in range(3)))

center = (min_co + max_co) / 2
size = (max_co - min_co).length
cam_dist = size * 2.0

# Set up camera
cam_data = bpy.data.cameras.new("RenderCam")
cam_obj = bpy.data.objects.new("RenderCam", cam_data)
bpy.context.scene.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj

# Set up lighting
light_data = bpy.data.lights.new("RenderLight", type="SUN")
light_data.energy = 3.0
light_obj = bpy.data.objects.new("RenderLight", light_data)
bpy.context.scene.collection.objects.link(light_obj)
light_obj.rotation_euler = (math.radians(45), 0, math.radians(45))

# Render settings
bpy.context.scene.render.engine = "BLENDER_EEVEE_NEXT"
bpy.context.scene.render.resolution_x = 512
bpy.context.scene.render.resolution_y = 512
bpy.context.scene.render.film_transparent = True
bpy.context.scene.render.image_settings.file_format = "PNG"

# Render from multiple angles
angles = [i * (2 * math.pi / num_views) for i in range(num_views)]
view_names = ["front", "right", "back", "left"] if num_views == 4 else [f"view_{{i}}" for i in range(num_views)]

for i, angle in enumerate(angles):
    x = center.x + cam_dist * math.sin(angle)
    y = center.y - cam_dist * math.cos(angle)
    z = center.z + cam_dist * 0.4
    cam_obj.location = (x, y, z)

    direction = center - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()

    name = view_names[i] if i < len(view_names) else f"view_{{i}}"
    bpy.context.scene.render.filepath = os.path.join(output_dir, f"{{name}}.png")
    bpy.ops.render.render(write_still=True)
    print(f"Rendered: {{name}}.png")

print(f"DONE: {{num_views}} views rendered to {{output_dir}}")
'''

    script_path = Path(output_dir) / "_render_views.py"
    script_path.write_text(render_script)

    cmd = [blender_path, "--background", "--python", str(script_path)]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        rendered = list(Path(output_dir).glob("*.png"))
        return json.dumps({
            "returncode": result.returncode,
            "rendered_images": [str(p) for p in rendered],
            "count": len(rendered),
            "stdout": result.stdout[-2000:],
            "stderr": result.stderr[-1000:] if result.returncode != 0 else "",
        })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Render timed out after 120 seconds"})


def inspect_geometry(blend_file: str, blender_path: str = "blender") -> str:
    """Inspect a .blend file and return geometry stats (objects, verts, bounds, materials).

    Args:
        blend_file: Path to the .blend file to inspect.
        blender_path: Path to Blender binary.
    """
    blend = Path(blend_file)
    if not blend.exists():
        return json.dumps({"error": f"Blend file not found: {blend_file}"})

    inspect_script = f'''
import bpy
import json
import mathutils

bpy.ops.wm.open_mainfile(filepath="{blend.as_posix()}")

objects = []
for obj in bpy.context.scene.objects:
    if obj.type != "MESH":
        continue
    mesh = obj.data
    min_co = mathutils.Vector((float("inf"),) * 3)
    max_co = mathutils.Vector((float("-inf"),) * 3)
    for v in mesh.vertices:
        world_co = obj.matrix_world @ v.co
        min_co = mathutils.Vector((min(min_co[i], world_co[i]) for i in range(3)))
        max_co = mathutils.Vector((max(max_co[i], world_co[i]) for i in range(3)))

    objects.append({{
        "name": obj.name,
        "parent": obj.parent.name if obj.parent else None,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.polygons),
        "origin": list(obj.location),
        "bbox_min": list(min_co),
        "bbox_max": list(max_co),
        "materials": [m.name for m in obj.data.materials if m],
    }})

print("GEOMETRY_JSON:" + json.dumps({{"objects": objects, "total_objects": len(objects)}}))
'''

    script_path = Path(tempfile.mkdtemp()) / "_inspect.py"
    script_path.write_text(inspect_script)

    try:
        result = subprocess.run(
            [blender_path, "--background", "--python", str(script_path)],
            capture_output=True, text=True, timeout=60,
        )
        for line in result.stdout.splitlines():
            if line.startswith("GEOMETRY_JSON:"):
                return line[len("GEOMETRY_JSON:"):]

        return json.dumps({"error": "No geometry data returned", "stderr": result.stderr[-1000:]})
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Inspection timed out"})


def export_usd(blend_file: str, output_path: str, blender_path: str = "blender") -> str:
    """Export a .blend file to USD format.

    Args:
        blend_file: Path to the .blend file to export.
        output_path: Path for the output .usd file.
        blender_path: Path to Blender binary.
    """
    blend = Path(blend_file)
    if not blend.exists():
        return json.dumps({"error": f"Blend file not found: {blend_file}"})

    os.makedirs(Path(output_path).parent, exist_ok=True)

    export_script = f'''
import bpy

bpy.ops.wm.open_mainfile(filepath="{blend.as_posix()}")
bpy.ops.wm.usd_export(
    filepath="{Path(output_path).as_posix()}",
    export_textures=True,
    relative_paths=True,
    export_materials=True,
    generate_cycles_shaders=False,
)
print("EXPORTED: {Path(output_path).as_posix()}")
'''

    script_path = Path(tempfile.mkdtemp()) / "_export_usd.py"
    script_path.write_text(export_script)

    try:
        result = subprocess.run(
            [blender_path, "--background", "--python", str(script_path)],
            capture_output=True, text=True, timeout=120,
        )
        usd_path = Path(output_path)
        if usd_path.exists():
            return json.dumps({
                "success": True,
                "usd_path": str(usd_path),
                "size_bytes": usd_path.stat().st_size,
            })
        else:
            return json.dumps({
                "error": "USD file was not created",
                "stderr": result.stderr[-1000:],
            })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Export timed out"})


def write_file(file_path: str, content: str) -> str:
    """Write content to a file on disk.

    Args:
        file_path: Absolute path to write the file.
        content: The text content to write.
    """
    path = Path(file_path)
    os.makedirs(path.parent, exist_ok=True)
    path.write_text(content)
    return json.dumps({"written": str(path), "size_bytes": path.stat().st_size})


def read_file(file_path: str) -> str:
    """Read content from a file on disk.

    Args:
        file_path: Absolute path to the file to read.
    """
    path = Path(file_path)
    if not path.exists():
        return json.dumps({"error": f"File not found: {file_path}"})
    content = path.read_text()
    return json.dumps({"path": str(path), "content": content[:50000]})


def list_files(directory: str, pattern: str = "*") -> str:
    """List files in a directory matching a glob pattern.

    Args:
        directory: Directory to list.
        pattern: Glob pattern (default: '*').
    """
    d = Path(directory)
    if not d.exists():
        return json.dumps({"error": f"Directory not found: {directory}"})
    files = sorted(str(p) for p in d.glob(pattern))
    return json.dumps({"directory": str(d), "files": files, "count": len(files)})
