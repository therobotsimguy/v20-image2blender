#!/usr/bin/env python3
"""V20: image2blender — Purely agentic image-to-USD pipeline via Blender.

Uses Claude API Tool Runner to drive the entire pipeline:
  Image → Vision Analysis → Part Classification → Blender Script
  → Run Blender → Render Views → Visual Critique → Iterate → Export USD

Usage:
    python -m v20_image2blender.pipeline --image photo.png --output ./output
    python -m v20_image2blender.pipeline --image photo.png --output ./output --model claude-sonnet-4-6
"""

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import anthropic
from anthropic import beta_tool

from . import tools as T

# ── Skill loader ────────────────────────────────────────────────────

SKILLS_DIR = Path(__file__).parent.parent / "skills"

def load_skills() -> str:
    """Load all 8 skills into a combined system context string."""
    skill_texts = []
    for skill_dir in sorted(SKILLS_DIR.iterdir()):
        skill_file = skill_dir / "SKILL.md"
        if skill_file.exists():
            content = skill_file.read_text()
            skill_texts.append(f"<skill name=\"{skill_dir.name}\">\n{content}\n</skill>")
    return "\n\n".join(skill_texts)


# ── Tool definitions ────────────────────────────────────────────────

@beta_tool
def analyze_image(image_path: str) -> str:
    """Read an image file and return base64-encoded content for vision analysis.

    Args:
        image_path: Path to the input image file.
    """
    return T.analyze_image(image_path)


@beta_tool
def run_blender(script_path: str, output_dir: str) -> str:
    """Execute a Blender Python script in headless mode. Returns stdout/stderr.

    Args:
        script_path: Path to the Blender Python script to execute.
        output_dir: Working directory for Blender output files.
    """
    blender = os.environ.get("BLENDER_PATH", "blender")
    return T.run_blender(script_path, output_dir, blender_path=blender)


@beta_tool
def render_views(blend_file: str, output_dir: str) -> str:
    """Render 4 views (front/right/back/left) of a .blend file as PNG images for visual inspection.

    Args:
        blend_file: Path to the .blend file to render.
        output_dir: Directory to save rendered PNG images.
    """
    blender = os.environ.get("BLENDER_PATH", "blender")
    return T.render_views(blend_file, output_dir, blender_path=blender)


@beta_tool
def inspect_geometry(blend_file: str) -> str:
    """Inspect a .blend file and return geometry stats: objects, vertices, bounding boxes, materials, hierarchy.

    Args:
        blend_file: Path to the .blend file to inspect.
    """
    blender = os.environ.get("BLENDER_PATH", "blender")
    return T.inspect_geometry(blend_file, blender_path=blender)


@beta_tool
def export_usd(blend_file: str, output_path: str) -> str:
    """Export a .blend file to USD format with textures and materials.

    Args:
        blend_file: Path to the .blend file to export.
        output_path: Path for the output .usd file.
    """
    blender = os.environ.get("BLENDER_PATH", "blender")
    return T.export_usd(blend_file, output_path, blender_path=blender)


@beta_tool
def write_file(file_path: str, content: str) -> str:
    """Write text content to a file on disk. Use this to create Blender Python scripts.

    Args:
        file_path: Absolute path to write the file.
        content: The text content to write.
    """
    return T.write_file(file_path, content)


@beta_tool
def read_file(file_path: str) -> str:
    """Read text content from a file on disk.

    Args:
        file_path: Absolute path to the file to read.
    """
    return T.read_file(file_path)


@beta_tool
def list_files(directory: str, pattern: str = "*") -> str:
    """List files in a directory matching a glob pattern.

    Args:
        directory: Directory to list.
        pattern: Glob pattern (default: '*').
    """
    return T.list_files(directory, pattern)


ALL_TOOLS = [
    analyze_image,
    run_blender,
    render_views,
    inspect_geometry,
    export_usd,
    write_file,
    read_file,
    list_files,
]

# ── System prompt ───────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are V20, an expert agentic pipeline that converts a photograph of a real-world \
object into a simulation-ready 3D asset. Your output is a .blend file and a .usd \
file exported from Blender.

## Your Workflow

1. **Analyze** the input image with vision. Identify:
   - What the object is (cabinet, oven, cart, valve, etc.)
   - Its parts and how they move (doors, drawers, wheels, knobs)
   - Approximate dimensions from visual cues
   - Materials and colors

2. **Classify** each part using your SimReady knowledge:
   - Map each part to a behavior type (ROTATIONAL, LINEAR TRANSLATIONAL, etc.)
   - Look up joint parameters for the object category
   - Identify the mechanism type and DOF count

3. **Generate** a Blender Python script that creates the geometry:
   - Use bmesh for solid box-based geometry (no floating vertices)
   - Set origins at pivot/hinge points for revolute parts
   - Use 2mm clearance on all moving parts
   - Name parts with REV_/PRIS_/FIXED_ prefixes
   - Parent-child hierarchy: body is parent, moving parts are children
   - Apply materials with realistic colors and roughness
   - Save as .blend file

4. **Run** the script in Blender headless

5. **Inspect** the geometry — check object count, vertex count, hierarchy, bounds

6. **Render** multi-view images of the result

7. **Critique** the renders vs the input image:
   - Are proportions correct?
   - Are all parts present?
   - Do materials look right?
   - Is the hierarchy correct for articulation?

8. **Iterate** if needed — fix issues and re-run (max 3 iterations)

9. **Export** to USD

## Rules
- NEVER do mental arithmetic. Use Python calculations in your Blender scripts.
- Every moving part needs its origin at the correct pivot point.
- Revolute parts: origin at hinge edge. Prismatic parts: origin at back face.
- Handle cross-section must be < 80mm (Franka gripper limit).
- Handle diameter 15-40mm ideal for stable grasp.
- All geometry in meters. Blender scene units = meters.
- Export USD with textures using relative paths.

## Output Structure
Your final output directory should contain:
- `build_geometry.py` — the Blender script
- `asset.blend` — the Blender file
- `asset.usd` — the USD export
- `renders/` — multi-view render images
"""


# ── Pipeline runner ─────────────────────────────────────────────────

def run_pipeline(
    image_path: str,
    output_dir: str,
    model: str = "claude-opus-4-6",
    api_key: str | None = None,
    max_tokens: int = 64000,
    verbose: bool = False,
) -> dict:
    """Run the V20 agentic pipeline on an input image.

    Args:
        image_path: Path to the input image.
        output_dir: Directory for all output files.
        model: Claude model to use.
        api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var).
        max_tokens: Max output tokens per turn.
        verbose: Print agent messages as they arrive.

    Returns:
        dict with paths to output files.
    """
    image_path = str(Path(image_path).resolve())
    output_dir = str(Path(output_dir).resolve())
    os.makedirs(output_dir, exist_ok=True)

    # Load skills as system context
    skills_context = load_skills()

    system = SYSTEM_PROMPT + "\n\n## Skills Reference\n\n" + skills_context

    # Read the input image for the initial vision message
    with open(image_path, "rb") as f:
        image_data = base64.standard_b64encode(f.read()).decode("utf-8")

    suffix = Path(image_path).suffix.lower()
    media_type = {
        ".png": "image/png", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".webp": "image/webp",
    }.get(suffix, "image/png")

    # Build the initial user message with the image
    user_message = [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": image_data},
        },
        {
            "type": "text",
            "text": (
                f"Convert this object into a simulation-ready 3D asset.\n\n"
                f"Output directory: {output_dir}\n"
                f"Save the Blender script as: {output_dir}/build_geometry.py\n"
                f"Save the .blend file as: {output_dir}/asset.blend\n"
                f"Export USD to: {output_dir}/asset.usd\n"
                f"Render views to: {output_dir}/renders/\n\n"
                f"Analyze the image, generate the Blender script, run it, "
                f"inspect and render the result, critique it against this image, "
                f"iterate if needed, then export to USD."
            ),
        },
    ]

    # Initialize client
    client = anthropic.Anthropic(api_key=api_key)

    # Run the agentic loop via tool runner
    print(f"[V20] Starting pipeline: {image_path} → {output_dir}")
    print(f"[V20] Model: {model}")
    print(f"[V20] Skills loaded: {len(list(SKILLS_DIR.iterdir()))} skills")
    print()

    runner = client.beta.messages.tool_runner(
        model=model,
        max_tokens=max_tokens,
        system=system,
        thinking={"type": "adaptive"},
        tools=ALL_TOOLS,
        messages=[{"role": "user", "content": user_message}],
    )

    # Iterate through the agent's messages
    turn = 0
    for message in runner:
        turn += 1
        if verbose:
            for block in message.content:
                if block.type == "text":
                    print(f"[V20 Turn {turn}] {block.text[:500]}")
                elif block.type == "tool_use":
                    print(f"[V20 Turn {turn}] Tool: {block.name}({json.dumps(block.input)[:200]})")
                elif block.type == "thinking":
                    print(f"[V20 Turn {turn}] (thinking...)")
        else:
            # Compact progress
            tool_calls = [b.name for b in message.content if b.type == "tool_use"]
            if tool_calls:
                print(f"  Turn {turn}: {', '.join(tool_calls)}")
            else:
                text_blocks = [b for b in message.content if b.type == "text"]
                if text_blocks:
                    preview = text_blocks[-1].text[:120].replace("\n", " ")
                    print(f"  Turn {turn}: {preview}")

    # Collect results
    results = {
        "image_path": image_path,
        "output_dir": output_dir,
        "turns": turn,
    }

    out = Path(output_dir)
    if (out / "asset.blend").exists():
        results["blend_file"] = str(out / "asset.blend")
    if (out / "asset.usd").exists():
        results["usd_file"] = str(out / "asset.usd")

    renders = list((out / "renders").glob("*.png")) if (out / "renders").exists() else []
    results["renders"] = [str(r) for r in renders]

    print()
    print(f"[V20] Pipeline complete in {turn} turns")
    if "usd_file" in results:
        print(f"[V20] USD: {results['usd_file']}")
    if "blend_file" in results:
        print(f"[V20] Blend: {results['blend_file']}")
    if renders:
        print(f"[V20] Renders: {len(renders)} views")

    return results


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="V20: image2blender — Agentic image-to-USD pipeline",
    )
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--model", default="claude-opus-4-6", help="Claude model ID")
    parser.add_argument("--api-key", default=None, help="Anthropic API key (or set ANTHROPIC_API_KEY)")
    parser.add_argument("--verbose", action="store_true", help="Print full agent output")

    args = parser.parse_args()

    results = run_pipeline(
        image_path=args.image,
        output_dir=args.output,
        model=args.model,
        api_key=args.api_key,
        verbose=args.verbose,
    )

    # Exit with error if no USD was produced
    if "usd_file" not in results:
        print("[V20] ERROR: No USD file was produced", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
