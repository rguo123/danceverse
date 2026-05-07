"""Sample frames from a local dance video and ask Gemini for a summary, a detailed dance description, and style or mood tags."""

from __future__ import annotations

import argparse
import io
import json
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


def sample_frames(video_path: Path, num_frames: int = 32) -> list[Image.Image]:
    """
    Open a local video and return evenly spaced PIL images from a continuous
    time window in the middle of the video.
    """
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    # We read the video's frame rate and total frame count so we can estimate
    # its duration and convert time windows into frame indices.
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 0:
        capture.release()
        raise ValueError(f"Could not read video metadata from: {video_path}")

    duration_seconds = total_frames / fps

    # We use a middle window because dance recognition usually benefits from
    # seeing a short continuous phrase instead of a few sparse frames spread
    # across unrelated moments in the full video.
    window_length_seconds = min(15.0, duration_seconds)

    # If the video is longer than 15 seconds, center a 15-second window in the
    # middle. If it is shorter, the window becomes the entire video.
    middle_time_seconds = duration_seconds / 2
    start_time_seconds = max(0.0, middle_time_seconds - (window_length_seconds / 2))
    end_time_seconds = min(duration_seconds, start_time_seconds + window_length_seconds)

    start_frame = int(start_time_seconds * fps)
    end_frame = max(start_frame, int(end_time_seconds * fps) - 1)

    # Choose evenly spaced frame indices across the selected continuous window.
    # This keeps the samples temporally ordered while making the motion signal
    # much denser than sampling a few frames across the full video.
    frame_indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)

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


def build_prompt() -> str:
    """
    Build the instruction we want to send alongside the sampled frames.
    """
    return """
You are analyzing a sequence of sampled frames from a dance class video. The frames are temporally ordered and all come from one continuous window of the same dance video. Multiple dancers may be visible, typically students learning a routine from an instructor. Your job is to describe the choreography itself, not the individual dancers' execution.

Focus on what the movement IS, not whether it is performed well. If the dancers vary in skill, describe the choreography being attempted (usually the dominant pattern across the group or the most visible dancer leading).

Output a single JSON object with the exact schema below. Fill every field. If a field truly does not apply or cannot be determined from the frames, write "unclear" — do not invent details.

Use concrete movement vocabulary. Prefer specific terms like "jacking," "tutting," "pocketed groove," "muscular contraction," "whipping arm circles," "grounded bounce," "isolations," "sustained phrasing," "weight transfer," "staccato hits," "rolling shapes" over generic words like "energetic" or "smooth." When street-style foundation vocabulary is visible, name it directly (footwork, points, locks, pops, waves, glides, tuts, whips, etc.).

Schema:

{{
  "body_emphasis": "1-2 sentences naming which body parts lead the movement and which are subordinate. Examples: 'arms drive the phrase with the legs holding a stationary base,' 'footwork patterns dominate while the upper body stays loose,' 'chest and hips lead with isolations layered into the arms.'",

  "texture": "1-2 sentences on the qualitative feel of the movement. Address whether it is sharp or smooth, dense or sparse, layered or single-focus, sustained or punctuated. Use vocabulary like 'staccato,' 'rolling,' 'crisp,' 'rubbery,' 'cutting,' 'flowing,' 'fragmented,' 'continuous.'",

  "musicality": "1-2 sentences on the relationship to rhythm. Is the dancer hitting on counts, syncopating between them, riding the bassline with continuous bounce, or playing with off-beats? Does the movement sit in the pocket of the beat or float above it? Note any visible response to specific musical elements (kick, snare, melody, vocals).",

  "energy": "1-2 sentences on the energetic quality. Address whether the movement is grounded (low center of gravity, weight in the floor) or lifted (extended through the spine, reaching upward), contained or expansive in spatial range, low-effort or athletically committed.",

  "foundation_cues": "1-3 sentences identifying any visible street-dance foundation vocabulary. Name foundations directly when present:
    - house: jacking through the chest, footwork patterns (shuffles, stomps, sidewalks), lofting between feet, riding a four-on-the-floor pulse
    - hip hop: grounded bounce, rocking and twisting, social-step references, pocketed groove
    - popping: muscular contractions on hits, tutting, waving, gliding, robotic illusion work
    - locking: points, twirls, lock positions, funk-character timing, theatrical exaggeration
    - waacking: WRIST-LED whipping arm circles (the shoulder pivots, the wrist cracks at the end of the arm, multiple rotations per beat), held runway-style model poses, disco-rooted attitude with open presentational chest. Do NOT identify waacking based on arm-prominent movement alone — many styles use the arms expressively without being waacking. Look specifically for the wrist-leading whip motion AND the alternation with glamour poses.

  If the choreography draws from multiple foundations, say so. If the style is contemporary, jazz, ballet, or otherwise outside street-dance foundations, name that instead. For arm-prominent choreography that is not waacking, describe the arm movement directly (e.g., 'sustained reaching arm gestures,' 'sharp angular arm hits,' 'expressive arm flourishes') without using waacking vocabulary. Write 'unclear' only if no movement vocabulary is identifiable.",

  "tempo_feel": "1 sentence on perceived speed. Note whether the movement feels fast or slow independent of the music's actual BPM — a dancer can move slowly to a fast song and vice versa. Use vocabulary like 'rapid-fire,' 'languid,' 'driving,' 'unhurried,' 'frantic,' 'measured.'",

  "composition": "1 sentence describing the formation: solo, partner work, small group (3-5), large group (6+), or a single instructor with students copying behind. Note if the dancers are in a fixed formation, traveling through space, or arranged in lines.",

  "freeform_description": "2-3 evocative sentences capturing the overall character of the choreography in plain language a dancer would use to describe it to a friend. This is the human-facing summary — not a checklist, but a vivid impression. Pull from the structured fields above but write in a natural voice."
}}

Output only the JSON object. Do not include any text before or after.
""".strip()


def clean_json_response(response_text: str) -> str:
    """
    Gemini sometimes wraps JSON in Markdown code fences like ```json ... ```.
    This removes those wrappers so we can parse the text as JSON.
    """
    cleaned = response_text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        # Drop the first fence line, such as ```json or ```
        lines = lines[1:]

        # Drop the last fence line if it is a closing ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        cleaned = "\n".join(lines).strip()

    return cleaned


def parse_gemini_json(response_text: str) -> dict:
    """
    Clean the model output and parse it into a Python dictionary.
    """
    cleaned_text = clean_json_response(response_text)

    try:
        return json.loads(cleaned_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Gemini did not return valid JSON that could be parsed."
        ) from error


def save_description_json(video_path: Path, description_data: dict) -> Path:
    """
    Save one pretty-printed JSON file per video in data/descriptions/.
    """
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "data" / "descriptions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{video_path.stem}.json"
    output_path.write_text(json.dumps(description_data, indent=2), encoding="utf-8")
    return output_path


def describe_video(video_path: Path) -> str:
    """
    Sample frames from a video, send them to Gemini, and return the text response.
    """
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_KEY_HERE":
        raise ValueError("Set GEMINI_API_KEY in .env before running this script.")

    frames = sample_frames(video_path, num_frames=32)
    image_parts = [pil_image_to_part(frame) for frame in frames]
    prompt = build_prompt()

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

    # Convert the Gemini text response into real JSON data.
    parsed_result = parse_gemini_json(result)

    # Save one JSON file per video, using the video's stem as the filename.
    output_path = save_description_json(video_path, parsed_result)
    print(f"Saved JSON to: {output_path}")


if __name__ == "__main__":
    main()
