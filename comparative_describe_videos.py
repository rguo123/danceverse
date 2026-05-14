"""Create comparative Danceverse video descriptions with Gemini."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types

from describe_video import (
    clean_json_response,
    parse_gemini_json,
    upload_video,
    wait_for_uploaded_video,
)


PROMPT_TEMPLATES_DIR = Path(__file__).resolve().parent / "prompt_templates"
COMPARATIVE_PROMPT_TEMPLATE_PATH = PROMPT_TEMPLATES_DIR / "comparative_prompt.txt"
SYNTHESIS_PROMPT_TEMPLATE_PATH = PROMPT_TEMPLATES_DIR / "synthesis_prompt.txt"
TRANSIENT_API_ATTEMPTS = 3
TRANSIENT_API_BACKOFF_SECONDS = 10

T = TypeVar("T")

SINGLE_VIDEO_SCHEMA_FIELDS = [
    "body_emphasis",
    "texture",
    "musicality",
    "energy",
    "foundation_cues",
    "tempo_feel",
    "freeform_description",
]

COMPARATIVE_SCHEMA_FIELDS = [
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
        ]
    )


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
        raise ValueError("At least 3 videos are required for comparative groups.")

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
    Return the word Gemini should see in the comparative prompt.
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


def read_prompt_template(path: Path) -> str:
    """
    Read a prompt template from disk.
    """
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Prompt template not found: {path}") from error


def build_comparative_prompt(num_videos: int) -> str:
    """
    Build a prompt for comparing either three or four uploaded videos.
    """
    count_word = pretty_video_count(num_videos)
    video_keys = [f"video_{index}" for index in range(1, num_videos + 1)]
    key_list = ", ".join(video_keys)
    schema_shape = top_level_schema_shape(video_keys, COMPARATIVE_SCHEMA_FIELDS)

    template = read_prompt_template(COMPARATIVE_PROMPT_TEMPLATE_PATH)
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

    template = read_prompt_template(SYNTHESIS_PROMPT_TEMPLATE_PATH)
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


def group_metadata(
    group: list[Path],
    video_ids: dict[Path, str],
    videos_dir: Path,
    round_name: str,
    group_index: int,
    seed: int,
) -> dict:
    """
    Build stable metadata mapping video_1/video_2/etc. to local video identity.
    """
    mapping = {}
    for index, video_path in enumerate(group, start=1):
        mapping[f"video_{index}"] = {
            "video_id": video_ids[video_path],
            "filepath": str(video_path.relative_to(videos_dir)),
        }

    return {
        "round": round_name,
        "group_index": group_index,
        "seed": seed,
        "videos": mapping,
    }


def run_comparative_group(
    client: genai.Client,
    group: list[Path],
    model: str,
    fps: float,
    raw_response_path: Path,
) -> dict:
    """
    Upload one group and ask Gemini for comparative descriptions.
    """
    uploaded_files: list[types.File] = []
    processed_paths: list[Path] = []

    try:
        uploaded_files, processed_paths = upload_processed_videos(client, group, fps)
        prompt = build_comparative_prompt(len(group))
        response = retry_transient_api_call(
            f"generating comparative group for {', '.join(path.name for path in group)}",
            lambda: client.models.generate_content(
                model=model,
                contents=[prompt, *uploaded_files],
                config={"response_mime_type": "application/json"},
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
) -> list[tuple[dict, dict]]:
    """
    Run one comparative-description round and return result/metadata pairs.
    """
    groups = partition_videos(video_paths, group_size, seed)
    groups_dir = output_dir / round_name / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)

    round_outputs: list[tuple[dict, dict]] = []
    print(f"\n{round_name}: {len(groups)} groups with seed {seed}")

    for group_index, group in enumerate(groups):
        group_path = groups_dir / f"group_{group_index:03d}.json"
        metadata_path = groups_dir / f"group_{group_index:03d}_metadata.json"
        raw_response_path = groups_dir / f"group_{group_index:03d}_raw_response.txt"
        metadata = group_metadata(group, video_ids, videos_dir, round_name, group_index, seed)

        if group_path.exists() and not overwrite:
            print(f"SKIP {round_name} group {group_index:03d}: {group_path}")
            if not metadata_path.exists():
                write_json(metadata_path, metadata)
            round_outputs.append((read_json(group_path), read_json(metadata_path)))
            continue

        if not overwrite:
            recovered_result = read_recovered_response(raw_response_path)
            if recovered_result is not None:
                print(
                    f"RECOVER {round_name} group {group_index:03d}: "
                    f"{raw_response_path.with_name(raw_response_path.stem + '_cleaned' + raw_response_path.suffix)}"
                )
                write_json(group_path, recovered_result)
                write_json(metadata_path, metadata)
                round_outputs.append((recovered_result, metadata))
                continue

        print(
            f"PROCESS {round_name} group {group_index:03d}: "
            + ", ".join(video_ids[path] for path in group)
        )
        try:
            result = run_comparative_group(client, group, model, fps, raw_response_path)
        except Exception as error:
            video_list = ", ".join(video_ids[path] for path in group)
            raise RuntimeError(
                f"Failed while processing {round_name} group {group_index:03d} "
                f"({video_list})."
            ) from error
        write_json(group_path, result)
        write_json(metadata_path, metadata)
        round_outputs.append((result, metadata))

    return round_outputs


def collect_video_descriptions(
    round_outputs: list[tuple[dict, dict]],
) -> dict[str, list[dict]]:
    """
    Collect each video's comparative descriptions across round outputs.
    """
    descriptions_by_video: dict[str, list[dict]] = {}

    for group_result, metadata in round_outputs:
        for video_key, video_info in metadata["videos"].items():
            video_id = video_info["video_id"]
            if video_key not in group_result:
                raise ValueError(
                    f"Missing {video_key} in {metadata['round']} group "
                    f"{metadata['group_index']:03d} result."
                )

            descriptions_by_video.setdefault(video_id, []).append(group_result[video_key])

    return descriptions_by_video


def collect_group_lookup(
    round_outputs: list[tuple[dict, dict]],
) -> dict[str, str]:
    """
    Map each video_id to the group JSON path for one round.
    """
    group_lookup: dict[str, str] = {}

    for _group_result, metadata in round_outputs:
        group_path = (
            Path(metadata["round"])
            / "groups"
            / f"group_{metadata['group_index']:03d}.json"
        )

        for video_info in metadata["videos"].values():
            group_lookup[video_info["video_id"]] = str(group_path)

    return group_lookup


def build_master_index(
    video_paths: list[Path],
    video_ids: dict[Path, str],
    videos_dir: Path,
    output_dir: Path,
    round1_outputs: list[tuple[dict, dict]],
    round2_outputs: list[tuple[dict, dict]],
) -> dict:
    """
    Build a compact index from video_id to source, groups, and final output.
    """
    round1_groups = collect_group_lookup(round1_outputs)
    round2_groups = collect_group_lookup(round2_outputs)
    final_dir = output_dir / "final"

    index = {}
    for video_path in video_paths:
        video_id = video_ids[video_path]
        final_path = final_dir / f"{video_id}.json"
        index[video_id] = {
            "filepath": str(video_path.relative_to(videos_dir)),
            "round1_group": round1_groups[video_id],
            "round2_group": round2_groups[video_id],
            "final_description_path": str(final_path.relative_to(output_dir)),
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
                config={"response_mime_type": "application/json"},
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
    round1_by_video: dict[str, list[dict]],
    round2_by_video: dict[str, list[dict]],
    model: str,
    fps: float,
    overwrite: bool,
) -> None:
    """
    Create final standalone per-video JSON files.
    """
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nfinal: {len(video_paths)} videos")
    for video_path in video_paths:
        video_id = video_ids[video_path]
        final_path = final_dir / f"{video_id}.json"

        if final_path.exists() and not overwrite:
            print(f"SKIP final {video_id}: {final_path}")
            continue

        round1_descriptions = round1_by_video.get(video_id, [])
        round2_descriptions = round2_by_video.get(video_id, [])
        if len(round1_descriptions) != 1 or len(round2_descriptions) != 1:
            raise ValueError(
                f"Expected exactly one round 1 and one round 2 description for {video_id}."
            )

        print(f"PROCESS final {video_id}")
        result = run_synthesis(
            client=client,
            video_path=video_path,
            video_id=video_id,
            round1_description=round1_descriptions[0],
            round2_description=round2_descriptions[0],
            model=model,
            fps=fps,
            raw_response_path=final_dir / f"{video_id}_raw_response.txt",
        )
        write_json(final_path, result)


def parse_args() -> argparse.Namespace:
    """
    Parse command-line options for the comparative pipeline.
    """
    parser = argparse.ArgumentParser(
        description="Create comparative Danceverse video descriptions with Gemini."
    )
    parser.add_argument("--videos-dir", type=Path, default=Path("data/videos"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/comparative_descriptions"),
    )
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate existing group and final JSON files.",
    )
    return parser.parse_args()


def main() -> None:
    """
    Run two comparative rounds, then synthesize final descriptions.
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
    print(f"Found {len(video_paths)} videos in {videos_dir}")
    print(f"Output directory: {output_dir}")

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

        round1_by_video = collect_video_descriptions(round1_outputs)
        round2_by_video = collect_video_descriptions(round2_outputs)

        run_final_synthesis(
            client=client,
            video_paths=video_paths,
            video_ids=video_ids,
            output_dir=output_dir,
            round1_by_video=round1_by_video,
            round2_by_video=round2_by_video,
            model=args.model,
            fps=args.fps,
            overwrite=args.overwrite,
        )

    index = build_master_index(
        video_paths=video_paths,
        video_ids=video_ids,
        videos_dir=videos_dir,
        output_dir=output_dir,
        round1_outputs=round1_outputs,
        round2_outputs=round2_outputs,
    )
    index_path = output_dir / "index.json"
    write_json(index_path, index)
    print(f"Wrote index: {index_path}")

    print("\nComparative pipeline complete.")


if __name__ == "__main__":
    main()
