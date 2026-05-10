"""Upload a local dance video and ask Gemini for a summary, a detailed dance description, and style or mood tags."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


SUPPORTED_VIDEO_EXTENSIONS = {".mp4"}
GEMINI_UPLOAD_DISPLAY_NAME = "dance_video.mp4"


def resolve_video_path(video_path: Path) -> Path:
    """
    Resolve the input path. Relative paths are interpreted from the project root
    so the script still works when launched from another directory.
    """
    if video_path.is_absolute():
        return video_path

    project_root = Path(__file__).resolve().parent
    return (project_root / video_path).resolve()


def upload_video(client: genai.Client, video_path: Path) -> types.File:
    """
    Upload a local video file to Gemini and return the uploaded file object.
    """
    return client.files.upload(
        file=video_path,
        config={
            "display_name": GEMINI_UPLOAD_DISPLAY_NAME,
            "mime_type": "video/mp4",
        },
    )


def create_downsampled_video(video_path: Path, fps: float) -> Path:
    """
    Create a temporary MP4 with fewer video frames and the original audio track.
    """
    if fps <= 0:
        raise ValueError("--fps must be greater than 0.")

    temp_file = tempfile.NamedTemporaryFile(
        prefix="dance_video_",
        suffix=".mp4",
        delete=False,
    )
    output_path = Path(temp_file.name)
    temp_file.close()

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps:g}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-c:a",
        "copy",
        str(output_path),
    ]

    try:
        subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError as error:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            "ffmpeg is required to process videos before upload. "
            "Install ffmpeg and try again."
        ) from error
    except subprocess.CalledProcessError as error:
        output_path.unlink(missing_ok=True)
        details = error.stderr.strip() or error.stdout.strip()
        message = "ffmpeg failed while processing the video. ffmpeg is required."
        if details:
            message = f"{message}\n\nffmpeg output:\n{details}"
        raise RuntimeError(message) from error

    return output_path


def wait_for_uploaded_video(
    client: genai.Client,
    uploaded_video: types.File,
    timeout_seconds: int = 300,
    poll_seconds: int = 5,
) -> types.File:
    """
    Wait until Gemini has finished processing the uploaded video.
    """
    if not uploaded_video.name:
        raise ValueError("Gemini did not return a file name for the uploaded video.")

    deadline = time.monotonic() + timeout_seconds
    current_video = uploaded_video

    while current_video.state == types.FileState.PROCESSING:
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for Gemini to process: {uploaded_video.name}"
            )

        time.sleep(poll_seconds)
        current_video = client.files.get(name=uploaded_video.name)

    if current_video.state == types.FileState.FAILED:
        raise ValueError(f"Gemini failed to process uploaded video: {uploaded_video.name}")

    return current_video


def build_prompt() -> str:
    """
    Build the instruction we want to send alongside the uploaded video.
    """
    return """
You are analyzing a dance class video, including both the visual movement and the audio track. Multiple dancers may be visible, typically students learning a routine from an instructor. Your job is to describe the choreography itself, not the individual dancers' execution.

Focus on what the movement IS, not whether it is performed well. If the dancers vary in skill, describe the choreography being attempted (usually the dominant pattern across the group or the most visible dancer leading).

Output a single JSON object with the exact schema below. Fill every field. If a field truly does not apply or cannot be determined from the video and audio, write "unclear" — do not invent details.

Use concrete movement vocabulary. Prefer specific terms like "jacking," "tutting," "pocketed groove," "muscular contraction," "whipping arm circles," "grounded bounce," "isolations," "sustained phrasing," "weight transfer," "staccato hits," "rolling shapes" over generic words like "energetic" or "smooth." When street-style foundation vocabulary is visible, name it directly (footwork, points, locks, pops, waves, glides, tuts, whips, etc.).

Schema:

{{
  "body_emphasis": "1-2 sentences naming which body parts lead the movement and which are subordinate. Examples: 'arms drive the phrase with the legs holding a stationary base,' 'footwork patterns dominate while the upper body stays loose,' 'chest and hips lead with isolations layered into the arms.'",

  "texture": "1-2 sentences on the qualitative feel of the movement. Address whether it is sharp or smooth, dense or sparse, layered or single-focus, sustained or punctuated. Use vocabulary like 'staccato,' 'rolling,' 'crisp,' 'rubbery,' 'cutting,' 'flowing,' 'fragmented,' 'continuous.'",

  "musicality": "1-2 sentences on the relationship to the heard rhythm. Is the dancer hitting on counts, syncopating between them, riding the bassline with continuous bounce, or playing with off-beats? Does the movement sit in the pocket of the beat or float above it? Note any response to specific musical elements you can hear, such as kick, snare, melody, vocals, accents, breaks, or tempo changes.",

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


def describe_video(video_path: Path, fps: float = 10) -> str:
    """
    Downsample, upload a video, send it to Gemini, and return the text response.
    """
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_KEY_HERE":
        raise ValueError("Set GEMINI_API_KEY in .env before running this script.")

    prompt = build_prompt()
    processed_video_path = create_downsampled_video(video_path, fps)

    try:
        # The modern SDK uses genai.Client and client.models.generate_content().
        with genai.Client(api_key=api_key) as client:
            uploaded_video = upload_video(client, processed_video_path)

            try:
                uploaded_video = wait_for_uploaded_video(client, uploaded_video)
                response = client.models.generate_content(
                    model="gemini-2.5-pro",
                    contents=[prompt, uploaded_video],
                )
            finally:
                if uploaded_video.name:
                    try:
                        client.files.delete(name=uploaded_video.name)
                    except Exception as cleanup_error:
                        print(
                            "Warning: could not delete uploaded Gemini file "
                            f"{uploaded_video.name}: {cleanup_error}",
                            file=sys.stderr,
                        )
    finally:
        processed_video_path.unlink(missing_ok=True)

    return response.text or "No text was returned by Gemini."


def main():
    parser = argparse.ArgumentParser(
        description="Describe a local dance video with Gemini."
    )
    parser.add_argument(
        "video_path",
        type=Path,
        help="Path to a local .mp4 file, for example: data/my_dance_video.mp4",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10,
        help="Frame rate for the temporary video uploaded to Gemini. Default: 10",
    )
    args = parser.parse_args()

    video_path = resolve_video_path(args.video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("This script currently expects a local .mp4 file.")

    print(f"\nAnalyzing video: {video_path}\n")
    result = describe_video(video_path, fps=args.fps)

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
