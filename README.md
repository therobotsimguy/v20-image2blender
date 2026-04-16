# V20: image2blender

Purely agentic pipeline that converts a photograph of a real-world object into a simulation-ready 3D USD asset via Blender.

**Powered by Claude API Tool Runner** — the agent analyzes the image, generates Blender Python scripts, runs them headless, renders multi-view images, critiques its own output, iterates, and exports to USD.

## Architecture

```
Image
  → Claude Vision (analyze object, parts, materials)
  → Part Classification (behaviors, joints, mechanisms)
  → Blender Script Generation (bmesh geometry, hierarchy, materials)
  → Run Blender Headless
  → Inspect Geometry (vertices, bounds, hierarchy)
  → Render Multi-View (front/right/back/left)
  → Visual Critique (compare render vs input image)
  → Iterate if needed (max 3 rounds)
  → Export USD
```

## Knowledge Base (8 Skills)

The agent has access to 8 domain-specific skills:

| Skill | Purpose |
|---|---|
| `blender-3d-generation` | LLM-driven Blender architectures (SceneCraft, Proc3D) |
| `simready-behaviors` | 16 behavior types for articulated parts |
| `simready-joint-params` | Joint parameters for 20 object categories |
| `simready-mechanism-lookup` | DOF/joint types for 100 mechanisms |
| `simready-math` | Geometry calculations (positions, quaternions, mass) |
| `robot-model` | Franka Panda specs for manipulation constraints |
| `articulation-pipelines` | SOTA mesh-to-articulated approaches |
| `simready-criteria` | 7 criteria defining a SimReady asset |

## Setup

```bash
pip install -e .
export ANTHROPIC_API_KEY=sk-ant-...
```

Requires Blender installed and on PATH (or set `BLENDER_PATH`):
```bash
export BLENDER_PATH=/path/to/blender
```

## Usage

```bash
# Basic usage
python -m v20_image2blender.pipeline --image photo.png --output ./output

# With verbose agent output
python -m v20_image2blender.pipeline --image photo.png --output ./output --verbose

# Using Sonnet for faster/cheaper runs
python -m v20_image2blender.pipeline --image photo.png --output ./output --model claude-sonnet-4-6
```

## Output

```
output/
├── build_geometry.py   # Generated Blender Python script
├── asset.blend         # Blender file
├── asset.usd           # USD export
└── renders/            # Multi-view PNG renders
    ├── front.png
    ├── right.png
    ├── back.png
    └── left.png
```

## Tools

The agent has 8 tools:

| Tool | Description |
|---|---|
| `analyze_image` | Read image for vision analysis |
| `write_file` | Write Blender scripts to disk |
| `run_blender` | Execute Blender Python headless |
| `inspect_geometry` | Get mesh stats from .blend file |
| `render_views` | Render 4-view PNGs of .blend |
| `export_usd` | Export .blend to .usd |
| `read_file` | Read any file |
| `list_files` | List directory contents |
