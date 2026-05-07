"""Sample frames from a local dance video and ask Gemini for a summary, a detailed dance description, and style or mood tags."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov"}


def resolve_video_path(video_path: Path) -> Path:
    """
    Resolve the input path. Relative paths are interpreted from the project root
    so the script still works when launched from another directory.
    """
    if video_path.is_absolute():
        return video_path

    project_root = Path(__file__).resolve().parent
    return (project_root / video_path).resolve()


def sample_frames(video_path: Path, num_frames: int = 6) -> list[Image.Image]:
    """
    Open a local video and return a small set of evenly spaced PIL images.
    """
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        capture.release()
        raise ValueError(f"Could not read frame count from: {video_path}")

    # Pick frame positions that are spread across the whole video.
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frames: list[Image.Image] = []
    for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()

        if not ok:
            continue

        # OpenCV gives us BGR pixels. PIL expects RGB, so we convert first.
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        frames.append(pil_image)

    capture.release()

    if not frames:
        raise ValueError(f"No frames could be sampled from: {video_path}")

    return frames


def pil_image_to_part(image: Image.Image) -> types.Part:
    """
    Convert a PIL image into a Gemini SDK image part.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    image_bytes = buffer.getvalue()
    return types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")


def build_prompt(video_path: Path) -> str:
    """
    Build the instruction we want to send alongside the sampled frames.
    """
    return f"""
You are analyzing a short dance video. Describe it for a clustering system that groups choreography by feel and style.

The video filename is: {video_path.name}

You are seeing 6 evenly spaced frames sampled from the video, not the full motion. Only infer musicality or beat-specific relationships if they are reasonably evident from the visual information available.

Respond in JSON with these fields:

{{
  "semantic_description": "2-4 sentences in your own words. Capture how the movement relates to the music if visually inferable, the texture and dynamics, any signature moves or shapes, and the overall energy. Avoid the tag vocabulary below — write like you'd describe it to another dancer.",

  "styles": [
    "Pick 1-3 from: hip hop, house, locking, popping, waacking. Use fusion, blend, or other if it doesn't fit. If it's clearly a commercial/jazz-funk/k-pop piece built on a hip hop foundation, say so in the description rather than forcing a tag."
  ],

  "dimensions": {{
    "flowy": "Score 1-3 if present: continuous, sustained, water-like movement",
    "groovy": "Score 1-3 if present: sits deep in the pocket, swing, swag",
    "intricate": "Score 1-3 if present: dense detail, layered micro-movements",
    "power": "Score 1-3 if present: attack, force, explosive intensity",
    "sharp": "Score 1-3 if present: crisp hits, clean accents, sudden stops/changes in direction"
  }},

  "notable": "Optional. One line on anything the tags miss — a specific musicality choice, a stylistic reference, or an unusual quality. Skip if nothing stands out."
}}

For dimensions, use numeric scores only. Only include dimensions scoring 1+. Omit dimensions scoring 0 entirely.

Return only valid JSON.
""".strip()


def describe_video(video_path: Path) -> str:
    """
    Sample frames from a video, send them to Gemini, and return the text response.
    """
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_KEY_HERE":
        raise ValueError("Set GEMINI_API_KEY in .env before running this script.")

    frames = sample_frames(video_path, num_frames=6)
    image_parts = [pil_image_to_part(frame) for frame in frames]
    prompt = build_prompt(video_path)

    # The modern SDK uses genai.Client and client.models.generate_content().
    with genai.Client(api_key=api_key) as client:
        response = client.models.generate_content(
            model="gemini-2.5-pro", 
            contents=[prompt, *image_parts],
        )

    return response.text or "No text was returned by Gemini."


def main():
    parser = argparse.ArgumentParser(
        description="Describe a local dance video with Gemini."
    )
    parser.add_argument(
        "video_path",
        type=Path,
        help="Path to a local .mp4 or .mov file, for example: data/my_dance_video.mp4",
    )
    args = parser.parse_args()

    video_path = resolve_video_path(args.video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("This script currently expects a local .mp4 or .mov file.")

    print(f"\nAnalyzing video: {video_path}\n")
    result = describe_video(video_path)

    print("=" * 80)
    print("GEMINI VIDEO DESCRIPTION")
    print("=" * 80)
    print(result)
    print("=" * 80)


if __name__ == "__main__":
    main()
