"""Get Danceverse video descriptions by comparing groups, then synthesizing final descriptions."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types


PROMPTS_DIR = Path(__file__).resolve().parent / "config" / "prompts"
PROMPT_VERSION_PATTERN = re.compile(r"^(?P<name>.+)_v(?P<version>\d+)\.txt$")
COMPARISON_PROMPT_NAME = "comparison"
SYNTHESIS_PROMPT_NAME = "synthesis"
GEMINI_UPLOAD_DISPLAY_NAME = "dance_video.mp4"
TRANSIENT_API_ATTEMPTS = 3
TRANSIENT_API_BACKOFF_SECONDS = 10
GEMINI_REQUEST_TIMEOUT_MS = 120_000

T = TypeVar("T")

COMPARISON_SCHEMA_FIELDS = [
    "body_emphasis",
    "texture",
    "musicality",
    "energy",
    "foundation_cues",
    "tempo_feel",
    "salient_differences",
    "freeform_description",
]


def is_transient_api_error(error: Exception) -> bool:
    """
    Return true for API failures that are worth retrying at this script layer.
    """
    status_code = getattr(error, "status_code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True

    text = str(error)
    return any(
        marker in text
        for marker in [
            "429",
            "500 INTERNAL",
            "502",
            "503",
            "504",
            "Internal error encountered",
            "ReadTimeout",
            "timed out",
            "timeout",
        ]
    )


def json_generation_config() -> dict:
    """
    Return common Gemini options for JSON responses.
    """
    return {
        "response_mime_type": "application/json",
        "http_options": {"timeout": GEMINI_REQUEST_TIMEOUT_MS},
    }


def retry_transient_api_call(label: str, operation: Callable[[], T]) -> T:
    """
    Retry transient Gemini API failures after the SDK has exhausted its own retry.
    """
    last_error: Optional[Exception] = None
    for attempt in range(1, TRANSIENT_API_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as error:
            if not is_transient_api_error(error):
                raise

            last_error = error
            if attempt == TRANSIENT_API_ATTEMPTS:
                break

            sleep_seconds = TRANSIENT_API_BACKOFF_SECONDS * attempt
            print(
                f"Warning: transient Gemini error during {label} "
                f"(attempt {attempt}/{TRANSIENT_API_ATTEMPTS}): {error}. "
                f"Retrying in {sleep_seconds}s.",
                file=sys.stderr,
            )
            time.sleep(sleep_seconds)

    raise RuntimeError(
        f"Gemini API failed during {label} after "
        f"{TRANSIENT_API_ATTEMPTS} attempts."
    ) from last_error


def resolve_project_path(path: Path) -> Path:
    """
    Resolve relative paths from the project root so the script works anywhere.
    """
    if path.is_absolute():
        return path

    project_root = Path(__file__).resolve().parent
    return (project_root / path).resolve()


def find_video_files(videos_dir: Path) -> list[Path]:
    """
    Recursively collect .mp4 files in deterministic order.
    """
    return sorted(path for path in videos_dir.rglob("*.mp4") if path.is_file())


def build_video_id_map(video_paths: list[Path], videos_dir: Path) -> dict[Path, str]:
    """
    Prefer filename stems, but use relative-path stems when duplicate names exist.
    """
    stem_counts: dict[str, int] = {}
    for video_path in video_paths:
        stem_counts[video_path.stem] = stem_counts.get(video_path.stem, 0) + 1

    video_ids: dict[Path, str] = {}
    for video_path in video_paths:
        if stem_counts[video_path.stem] == 1:
            video_id = video_path.stem
        else:
            relative_stem = video_path.relative_to(videos_dir).with_suffix("")
            video_id = "__".join(relative_stem.parts)

        video_ids[video_path] = video_id

    return video_ids


def partition_videos(
    video_paths: list[Path],
    group_size: int,
    seed: int,
) -> list[list[Path]]:
    """
    Shuffle deterministically and partition into mostly-3 groups.
    """
    shuffled = list(video_paths)
    random.Random(seed).shuffle(shuffled)

    if group_size != 3:
        groups = [
            shuffled[index : index + group_size]
            for index in range(0, len(shuffled), group_size)
        ]
        if any(len(group) not in {3, 4} for group in groups):
            raise ValueError(
                "--group-size must produce only 3- or 4-video groups. "
                "Use the default --group-size 3 for the prototype pipeline."
            )
        return groups

    total_videos = len(shuffled)
    if total_videos < 3:
        raise ValueError("At least 3 videos are required for comparison groups.")

    remainder = total_videos % 3
    if remainder == 0:
        group_lengths = [3] * (total_videos // 3)
    elif remainder == 1:
        if total_videos < 4:
            raise ValueError("At least 4 videos are required to make a remainder-1 group.")
        group_lengths = [4] + [3] * ((total_videos - 4) // 3)
    else:
        if total_videos < 8:
            raise ValueError(
                "At least 8 videos are required to avoid a remainder-2 group."
            )
        group_lengths = [4, 4] + [3] * ((total_videos - 8) // 3)

    groups: list[list[Path]] = []
    start = 0
    for group_length in group_lengths:
        groups.append(shuffled[start : start + group_length])
        start += group_length

    return groups


def pretty_video_count(num_videos: int) -> str:
    """
    Return the word Gemini should see in the comparison prompt.
    """
    if num_videos == 3:
        return "THREE"
    if num_videos == 4:
        return "FOUR"
    raise ValueError("Comparative prompts currently support only 3 or 4 videos.")


def schema_lines(fields: list[str]) -> str:
    """
    Render simple JSON-schema field guidance inside prompts.
    """
    lines = []
    for index, field in enumerate(fields):
        comma = "," if index < len(fields) - 1 else ""
        lines.append(f'    "{field}": "..."{comma}')

    return "\n".join(lines)


def top_level_schema_shape(video_keys: list[str], fields: list[str]) -> str:
    """
    Render the exact top-level JSON shape expected from Gemini.
    """
    objects = []
    for index, video_key in enumerate(video_keys):
        comma = "," if index < len(video_keys) - 1 else ""
        objects.append(f'  "{video_key}": {{\n{schema_lines(fields)}\n  }}{comma}')

    return "{\n" + "\n".join(objects) + "\n}"


def create_downsampled_video(video_path: Path, fps: float) -> Path:
    """
    Create a temporary low-FPS MP4 while preserving the original audio stream.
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


def read_prompt_template(path: Path) -> str:
    """
    Read a prompt template from disk.
    """
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Prompt template not found: {path}") from error


def latest_prompt_template_path(prompt_name: str) -> Path:
    """
    Return the highest versioned prompt path, falling back to the unversioned file.

    For example, comparison_v3.txt is preferred over comparison_v2.txt and
    comparison.txt. This keeps prompt iteration in config/prompts explicit while
    letting the pipeline use the latest version by default.
    """
    candidates: list[tuple[int, Path]] = []
    for path in PROMPTS_DIR.glob(f"{prompt_name}_v*.txt"):
        match = PROMPT_VERSION_PATTERN.match(path.name)
        if not match or match.group("name") != prompt_name:
            continue
        candidates.append((int(match.group("version")), path))

    if candidates:
        return max(candidates, key=lambda item: item[0])[1]

    return PROMPTS_DIR / f"{prompt_name}.txt"


def build_comparison_prompt(num_videos: int) -> str:
    """
    Build a prompt for comparing either three or four uploaded videos.
    """
    count_word = pretty_video_count(num_videos)
    video_keys = [f"video_{index}" for index in range(1, num_videos + 1)]
    key_list = ", ".join(video_keys)
    schema_shape = top_level_schema_shape(video_keys, COMPARISON_SCHEMA_FIELDS)

    template = read_prompt_template(latest_prompt_template_path(COMPARISON_PROMPT_NAME))
    return template.format(
        count_word=count_word,
        key_list=key_list,
        schema_shape=schema_shape,
    )


def build_synthesis_prompt(
    video_id: str,
    round1_description: dict,
    round2_description: dict,
) -> str:
    """
    Build a prompt for synthesizing one final standalone description.
    """
    # Keep video_id in the signature for local bookkeeping, but do not include
    # it in the prompt because filenames can leak style labels.
    _ = video_id
    round1_json = json.dumps(round1_description, indent=2)
    round2_json = json.dumps(round2_description, indent=2)

    template = read_prompt_template(latest_prompt_template_path(SYNTHESIS_PROMPT_NAME))
    return template.format(
        round1_json=round1_json,
        round2_json=round2_json,
    )


def write_json(path: Path, data: dict) -> None:
    """
    Save pretty JSON, creating parent folders first.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    """
    Read a JSON file into a dictionary.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def clean_json_response(response_text: str) -> str:
    """
    Remove Markdown code fences so model output can be parsed as JSON.
    """
    cleaned = response_text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = lines[1:]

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


def parse_response_json(response_text: str, raw_response_path: Path) -> dict:
    """
    Parse Gemini JSON, saving raw and cleaned text when parsing fails.
    """
    try:
        return parse_gemini_json(response_text)
    except ValueError as error:
        raw_response_path.parent.mkdir(parents=True, exist_ok=True)
        raw_response_path.write_text(response_text, encoding="utf-8")

        cleaned_path = raw_response_path.with_name(
            f"{raw_response_path.stem}_cleaned{raw_response_path.suffix}"
        )
        cleaned_path.write_text(clean_json_response(response_text), encoding="utf-8")

        raise ValueError(
            "Gemini did not return valid JSON. Saved the raw response to "
            f"{raw_response_path} and the cleaned response to {cleaned_path}."
        ) from error


def read_recovered_response(raw_response_path: Path) -> Optional[dict]:
    """
    Read a cleaned raw response left by a previous failed parse, if it is valid JSON.
    """
    cleaned_path = raw_response_path.with_name(
        f"{raw_response_path.stem}_cleaned{raw_response_path.suffix}"
    )
    if not cleaned_path.exists():
        return None

    try:
        return parse_gemini_json(cleaned_path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def delete_uploaded_file(client: genai.Client, uploaded_file: types.File) -> None:
    """
    Best-effort cleanup for Gemini Files API uploads.
    """
    if not uploaded_file.name:
        return

    try:
        client.files.delete(name=uploaded_file.name)
    except Exception as cleanup_error:
        print(
            f"Warning: could not delete uploaded Gemini file {uploaded_file.name}: "
            f"{cleanup_error}",
            file=sys.stderr,
        )


def upload_processed_videos(
    client: genai.Client,
    video_paths: list[Path],
    fps: float,
) -> tuple[list[types.File], list[Path]]:
    """
    Downsample and upload videos, returning uploaded File objects and temp paths.
    """
    processed_paths: list[Path] = []
    uploaded_files: list[types.File] = []

    try:
        for video_path in video_paths:
            processed_path = create_downsampled_video(video_path, fps)
            processed_paths.append(processed_path)

            uploaded_file = retry_transient_api_call(
                f"uploading {video_path.name}",
                lambda: upload_video(client, processed_path),
            )
            uploaded_file = retry_transient_api_call(
                f"processing uploaded {video_path.name}",
                lambda: wait_for_uploaded_video(client, uploaded_file),
            )
            uploaded_files.append(uploaded_file)
    except Exception:
        for uploaded_file in uploaded_files:
            delete_uploaded_file(client, uploaded_file)
        for processed_path in processed_paths:
            processed_path.unlink(missing_ok=True)
        raise

    return uploaded_files, processed_paths


def cleanup_uploads_and_temp_files(
    client: genai.Client,
    uploaded_files: list[types.File],
    processed_paths: list[Path],
) -> None:
    """
    Remove Gemini uploads and local temporary videos.
    """
    for uploaded_file in uploaded_files:
        delete_uploaded_file(client, uploaded_file)

    for processed_path in processed_paths:
        processed_path.unlink(missing_ok=True)


def group_context(
    group: list[Path],
    video_ids: dict[Path, str],
    videos_dir: Path,
    round_name: str,
    group_index: int,
    seed: int,
) -> dict:
    """
    Build stable metadata for one comparison group.
    """
    videos = {}
    for index, video_path in enumerate(group, start=1):
        videos[f"video_{index}"] = {
            "video_id": video_ids[video_path],
            "filepath": str(video_path.relative_to(videos_dir)),
        }

    return {
        "round": round_name,
        "group_index": group_index,
        "seed": seed,
        "videos": videos,
    }


def round_suffix(round_name: str) -> str:
    """
    Return the compact filename suffix for a comparison round.
    """
    if round_name.startswith("round"):
        return f"r{round_name.removeprefix('round')}"
    return round_name


def round_description_path(round_dir: Path, video_id: str, round_name: str) -> Path:
    """
    Return the per-video comparison description path for a round.
    """
    return round_dir / f"{video_id}.{round_suffix(round_name)}.json"


def write_round_descriptions(
    round_dir: Path,
    round_name: str,
    group_result: dict,
    context: dict,
) -> dict[str, dict]:
    """
    Split one group response into per-video round description JSON files.
    """
    descriptions_by_video = {}

    for video_key, video_info in context["videos"].items():
        if video_key not in group_result:
            raise ValueError(
                f"Missing {video_key} in {round_name} group "
                f"{context['group_index']:03d} result."
            )

        video_id = video_info["video_id"]
        description = group_result[video_key]
        write_json(round_description_path(round_dir, video_id, round_name), description)
        descriptions_by_video[video_id] = description

    return descriptions_by_video


def run_comparison_group(
    client: genai.Client,
    group: list[Path],
    model: str,
    fps: float,
    raw_response_path: Path,
) -> dict:
    """
    Upload one group and ask Gemini for comparison descriptions.
    """
    uploaded_files: list[types.File] = []
    processed_paths: list[Path] = []

    try:
        uploaded_files, processed_paths = upload_processed_videos(client, group, fps)
        prompt = build_comparison_prompt(len(group))
        response = retry_transient_api_call(
            f"generating comparison group for {', '.join(path.name for path in group)}",
            lambda: client.models.generate_content(
                model=model,
                contents=[prompt, *uploaded_files],
                config=json_generation_config(),
            ),
        )
        return parse_response_json(response.text or "", raw_response_path)
    finally:
        cleanup_uploads_and_temp_files(client, uploaded_files, processed_paths)


def run_round(
    client: genai.Client,
    round_name: str,
    seed: int,
    video_paths: list[Path],
    video_ids: dict[Path, str],
    videos_dir: Path,
    output_dir: Path,
    group_size: int,
    fps: float,
    model: str,
    overwrite: bool,
) -> dict[str, dict]:
    """
    Run one comparison-description round and return descriptions by video_id.
    """
    groups = partition_videos(video_paths, group_size, seed)
    round_dir = output_dir / round_name
    round_dir.mkdir(parents=True, exist_ok=True)

    descriptions_by_video: dict[str, dict] = {}
    group_contexts: list[dict] = []
    print(f"\n{round_name}: {len(groups)} groups with seed {seed}")

    for group_index, group in enumerate(groups):
        raw_response_path = round_dir / f"group_{group_index:03d}_raw_response.txt"
        context = group_context(group, video_ids, videos_dir, round_name, group_index, seed)
        group_contexts.append(context)

        existing_paths = [
            round_description_path(round_dir, video_info["video_id"], round_name)
            for video_info in context["videos"].values()
        ]
        if all(path.exists() for path in existing_paths) and not overwrite:
            print(f"SKIP {round_name} group {group_index:03d}: per-video files exist")
            for video_info in context["videos"].values():
                video_id = video_info["video_id"]
                descriptions_by_video[video_id] = read_json(
                    round_description_path(round_dir, video_id, round_name)
                )
            continue

        if not overwrite:
            recovered_result = read_recovered_response(raw_response_path)
            if recovered_result is not None:
                print(
                    f"RECOVER {round_name} group {group_index:03d}: "
                    f"{raw_response_path.with_name(raw_response_path.stem + '_cleaned' + raw_response_path.suffix)}"
                )
                descriptions_by_video.update(
                    write_round_descriptions(
                        round_dir,
                        round_name,
                        recovered_result,
                        context,
                    )
                )
                continue

        print(
            f"PROCESS {round_name} group {group_index:03d}: "
            + ", ".join(video_ids[path] for path in group)
        )
        try:
            result = run_comparison_group(client, group, model, fps, raw_response_path)
        except Exception as error:
            video_list = ", ".join(video_ids[path] for path in group)
            raise RuntimeError(
                f"Failed while processing {round_name} group {group_index:03d} "
                f"({video_list})."
            ) from error
        descriptions_by_video.update(
            write_round_descriptions(round_dir, round_name, result, context)
        )

    write_json(round_dir / "_groups.json", {"round": round_name, "groups": group_contexts})
    return descriptions_by_video


def final_structured_description_path(final_structured_dir: Path, video_id: str) -> Path:
    """
    Return the final structured description path for a video.
    """
    return final_structured_dir / f"{video_id}.description.json"


def build_master_index(
    video_paths: list[Path],
    video_ids: dict[Path, str],
    videos_dir: Path,
    output_dir: Path,
) -> dict:
    """
    Build a compact index from video_id to source and output artifacts.
    """
    round1_dir = output_dir / "round1"
    round2_dir = output_dir / "round2"
    final_structured_dir = output_dir / "final_structured"

    index = {}
    for video_path in video_paths:
        video_id = video_ids[video_path]
        final_structured_path = final_structured_description_path(
            final_structured_dir,
            video_id,
        )
        index[video_id] = {
            "filepath": str(video_path.relative_to(videos_dir)),
            "round1_description_path": str(
                round_description_path(round1_dir, video_id, "round1").relative_to(
                    output_dir
                )
            ),
            "round2_description_path": str(
                round_description_path(round2_dir, video_id, "round2").relative_to(
                    output_dir
                )
            ),
            "final_structured_description_path": str(
                final_structured_path.relative_to(output_dir)
            ),
        }

    return index


def run_synthesis(
    client: genai.Client,
    video_path: Path,
    video_id: str,
    round1_description: dict,
    round2_description: dict,
    model: str,
    fps: float,
    raw_response_path: Path,
) -> dict:
    """
    Upload one video and synthesize a standalone description from both rounds.
    """
    uploaded_files: list[types.File] = []
    processed_paths: list[Path] = []

    try:
        uploaded_files, processed_paths = upload_processed_videos(client, [video_path], fps)
        prompt = build_synthesis_prompt(video_id, round1_description, round2_description)
        response = retry_transient_api_call(
            f"generating final synthesis for {video_id}",
            lambda: client.models.generate_content(
                model=model,
                contents=[prompt, *uploaded_files],
                config=json_generation_config(),
            ),
        )
        return parse_response_json(response.text or "", raw_response_path)
    finally:
        cleanup_uploads_and_temp_files(client, uploaded_files, processed_paths)


def run_final_synthesis(
    client: genai.Client,
    video_paths: list[Path],
    video_ids: dict[Path, str],
    output_dir: Path,
    round1_by_video: dict[str, dict],
    round2_by_video: dict[str, dict],
    model: str,
    fps: float,
    overwrite: bool,
) -> None:
    """
    Create final standalone per-video JSON files.
    """
    final_structured_dir = output_dir / "final_structured"
    final_structured_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nfinal_structured: {len(video_paths)} videos")
    for video_path in video_paths:
        video_id = video_ids[video_path]
        final_path = final_structured_description_path(final_structured_dir, video_id)

        if final_path.exists() and not overwrite:
            print(f"SKIP final_structured {video_id}: {final_path}")
            continue

        round1_description = round1_by_video.get(video_id)
        round2_description = round2_by_video.get(video_id)
        if round1_description is None or round2_description is None:
            raise ValueError(
                f"Expected exactly one round 1 and one round 2 description for {video_id}."
            )

        print(f"PROCESS final_structured {video_id}")
        result = run_synthesis(
            client=client,
            video_path=video_path,
            video_id=video_id,
            round1_description=round1_description,
            round2_description=round2_description,
            model=model,
            fps=fps,
            raw_response_path=final_structured_dir / f"{video_id}_raw_response.txt",
        )
        write_json(final_path, result)


def parse_args() -> argparse.Namespace:
    """
    Parse command-line options for the comparison-to-synthesis pipeline.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Get Danceverse video descriptions through comparison rounds "
            "and final synthesis."
        )
    )
    parser.add_argument("--videos-dir", type=Path, default=Path("data_upload/compressed"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/descriptions"),
    )
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate existing round and structured final JSON files.",
    )
    return parser.parse_args()


def main() -> None:
    """
    Run two comparison rounds, then synthesize final descriptions.
    """
    args = parse_args()
    videos_dir = resolve_project_path(args.videos_dir)
    output_dir = resolve_project_path(args.output_dir)

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_KEY_HERE":
        raise ValueError("Set GEMINI_API_KEY in .env before running this script.")

    if args.group_size < 3:
        raise ValueError("--group-size must be at least 3.")

    if not videos_dir.exists():
        raise FileNotFoundError(f"Video folder not found: {videos_dir}")

    video_paths = find_video_files(videos_dir)
    if not video_paths:
        print(f"No .mp4 videos found in {videos_dir}.")
        return

    video_ids = build_video_id_map(video_paths, videos_dir)
    comparison_prompt_path = latest_prompt_template_path(COMPARISON_PROMPT_NAME)
    synthesis_prompt_path = latest_prompt_template_path(SYNTHESIS_PROMPT_NAME)

    print(f"Found {len(video_paths)} videos in {videos_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Comparison prompt: {comparison_prompt_path.name}")
    print(f"Synthesis prompt: {synthesis_prompt_path.name}")

    with genai.Client(api_key=api_key) as client:
        round1_outputs = run_round(
            client=client,
            round_name="round1",
            seed=args.seed,
            video_paths=video_paths,
            video_ids=video_ids,
            videos_dir=videos_dir,
            output_dir=output_dir,
            group_size=args.group_size,
            fps=args.fps,
            model=args.model,
            overwrite=args.overwrite,
        )
        round2_outputs = run_round(
            client=client,
            round_name="round2",
            seed=args.seed + 1,
            video_paths=video_paths,
            video_ids=video_ids,
            videos_dir=videos_dir,
            output_dir=output_dir,
            group_size=args.group_size,
            fps=args.fps,
            model=args.model,
            overwrite=args.overwrite,
        )

        run_final_synthesis(
            client=client,
            video_paths=video_paths,
            video_ids=video_ids,
            output_dir=output_dir,
            round1_by_video=round1_outputs,
            round2_by_video=round2_outputs,
            model=args.model,
            fps=args.fps,
            overwrite=args.overwrite,
        )

    index = build_master_index(
        video_paths=video_paths,
        video_ids=video_ids,
        videos_dir=videos_dir,
        output_dir=output_dir,
    )
    index_path = output_dir / "index.json"
    write_json(index_path, index)
    print(f"Wrote index: {index_path}")

    print("\nDescription pipeline complete.")


if __name__ == "__main__":
    main()
