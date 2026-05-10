"""Create comparative Danceverse video descriptions with Gemini."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from describe_video import (
    parse_gemini_json,
    upload_video,
    wait_for_uploaded_video,
)


SINGLE_VIDEO_SCHEMA_FIELDS = [
    "body_emphasis",
    "texture",
    "musicality",
    "energy",
    "foundation_cues",
    "tempo_feel",
    "composition",
    "freeform_description",
]

COMPARATIVE_SCHEMA_FIELDS = [
    "body_emphasis",
    "texture",
    "musicality",
    "energy",
    "foundation_cues",
    "tempo_feel",
    "composition",
    "salient_differences",
    "freeform_description",
]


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


def build_comparative_prompt(num_videos: int) -> str:
    """
    Build a prompt for comparing either three or four uploaded videos.
    """
    count_word = pretty_video_count(num_videos)
    video_keys = [f"video_{index}" for index in range(1, num_videos + 1)]
    key_list = ", ".join(video_keys)
    schema_shape = top_level_schema_shape(video_keys, COMPARATIVE_SCHEMA_FIELDS)

    return f"""
You are analyzing {count_word} different dance videos simultaneously. Multiple dancers may be visible, typically students learning from an instructor.

The uploaded videos are provided in order: the first uploaded video is video_1, the second uploaded video is video_2, and so on.

Your task is to describe the choreography itself, NOT the dancers' execution quality.

Use BOTH the visual movement and the accompanying audio/music when available. Analyze not just static positions, but movement dynamics over time: timing, rebound, momentum flow, phrasing, rhythmic attack, coordination changes, acceleration/deceleration, and how the choreography interacts with the music.

The key difference from ordinary captioning:
You must analyze the videos COMPARATIVELY.

Do not generate generic standalone descriptions that could apply equally well to all videos. Instead, use the presence of the other videos as context to identify the movement qualities that are MOST DISTINCTIVE about each choreography.

Focus on:
- what movement qualities dominate,
- what feels especially characteristic,
- what differentiates one choreography from the others,
- and what a dancer would immediately notice as stylistically salient.

Avoid generic filler language such as:
- "energetic choreography"
- "big arm movements"
- "grounded bounce"
- "dynamic movement"

unless those qualities are genuinely distinctive relative to the other videos.

Prefer concrete movement observations over abstract aesthetic labels.

GOOD:
- "continuous rebound through the torso with delayed timing behind the beat"
- "tight angular arm pathways with abrupt directional stops"
- "small intricate footwork layered under sustained upper-body phrasing"
- "movement momentum recycles continuously rather than resetting between accents"
- "wrist-led whipping arm circles alternating with held poses"

BAD:
- "groovy"
- "sharp"
- "flowy"
- "powerful"
- "expressive"

Do not merely list many unrelated traits. Prioritize the dominant movement philosophy of each choreography.

A description should NOT still make equal sense if attached to one of the other videos.

If dancers vary in skill, describe the choreography being attempted (usually the dominant movement pattern across the group or the clearest leading dancer).

Return ONLY a JSON object with keys {key_list}. Each video key should contain these fields:

- body_emphasis
- texture
- musicality
- energy
- foundation_cues
- tempo_feel
- composition
- salient_differences
- freeform_description

Field guidance:

- body_emphasis:
  1-2 sentences naming which body parts lead the movement and how coordination is distributed through the body. Emphasize what is most distinctive relative to the other videos.

- texture:
  1-2 sentences describing the qualitative movement texture relative to the other videos. Address whether the movement is fragmented, continuous, elastic, crisp, dense, sparse, layered, rolling, punctuated, suspended, rubbery, cutting, or flowing.

- musicality:
  1-2 sentences describing the relationship to rhythm and music. Note whether the choreography rides behind the beat, attacks counts directly, syncopates, sustains through phrases, responds to kicks/snares/melody/vocals, or maintains continuous groove.

- energy:
  1-2 sentences describing energetic organization. Address grounding vs lift, containment vs expansion, low-effort groove vs athletic attack, and how momentum moves through the body.

- foundation_cues:
  1-3 sentences identifying visible movement vocabulary or stylistic foundations. Name specific foundations directly when clearly present (house, hip hop, popping, locking, waacking, contemporary, jazz, ballet, etc.).

  Do NOT identify waacking based solely on arm-heavy movement. Look specifically for:
  - wrist-led whipping mechanics
  - multiple arm rotations
  - shoulder-driven whip initiation
  - alternating runway/model-like poses
  - disco-rooted presentational attitude

  If choreography uses expressive arms without these mechanics, describe the arm movement directly instead of labeling it waacking.

- tempo_feel:
  1 sentence describing perceived movement speed and pacing independent of the music's actual BPM.

- composition:
  1 sentence describing formation structure and spatial organization.

- salient_differences:
  2-4 sentences explicitly describing what most distinguishes this choreography from the other videos in this comparison set. Mention other videos only as generic labels like "the other videos" or "the group," not by title or filename.

- freeform_description:
  2-3 vivid sentences describing the overall feel of the choreography in natural dancer-to-dancer language. Focus on the dominant stylistic impression rather than a checklist of features.

Use this exact top-level shape:
{schema_shape}

Output ONLY the JSON object. Do not include any text before or after.
""".strip()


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

    return f"""
You are given:
- one dance video
- and two prior comparative descriptions of that same video, each generated in a different comparison context.

Your task is to produce a SINGLE standalone description of the target choreography.

Use the comparison notes to identify what is genuinely salient, stable, and characteristic about this choreography, but treat the VIDEO itself as the primary source of truth.

Do NOT mention the other videos or say phrases like:
- "compared to"
- "unlike the others"
- "relative to the group"

Only preserve traits that:
- are clearly supported by the video itself,
- and/or appear plausibly and consistently across the comparison notes.

If the comparison notes conflict, prioritize:
1. what is visually/audibly evident in the video,
2. traits that recur across both descriptions,
3. dominant movement characteristics over minor details.

Do not average together many unrelated traits. Prioritize the dominant movement philosophy of the choreography.

Avoid generic filler language such as:
- "energetic choreography"
- "dynamic movement"
- "big arm movements"
unless genuinely informative.

Prefer concrete movement observations over abstract aesthetic labels.

Return ONLY a JSON object using this schema:

- body_emphasis
- texture
- musicality
- energy
- foundation_cues
- tempo_feel
- composition
- salient_characteristics
- freeform_description

Field guidance:

- body_emphasis:
  1-2 sentences describing which body parts initiate and organize the movement.

- texture:
  1-2 sentences describing movement texture: fragmented, continuous, elastic, crisp, rolling, punctuated, layered, suspended, etc.

- musicality:
  1-2 sentences describing rhythmic relationship to the music and timing behavior.

- energy:
  1-2 sentences describing grounding vs lift, containment vs expansion, momentum flow, and attack quality.

- foundation_cues:
  1-3 sentences identifying visible movement vocabulary or stylistic foundations when clearly present.

- tempo_feel:
  1 sentence describing perceived movement pacing independent of BPM.

- composition:
  1 sentence describing formation and spatial organization.

- salient_characteristics:
  2-4 sentences describing the most characteristic and stylistically distinctive movement qualities of the choreography itself.

- freeform_description:
  2-3 vivid sentences describing the choreography in natural dancer-to-dancer language.

Prior comparative description from round 1:
{round1_json}

Prior comparative description from round 2:
{round2_json}
""".strip()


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

            uploaded_file = upload_video(client, processed_path)
            uploaded_file = wait_for_uploaded_video(client, uploaded_file)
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
) -> dict:
    """
    Upload one group and ask Gemini for comparative descriptions.
    """
    uploaded_files: list[types.File] = []
    processed_paths: list[Path] = []

    try:
        uploaded_files, processed_paths = upload_processed_videos(client, group, fps)
        prompt = build_comparative_prompt(len(group))
        response = client.models.generate_content(
            model=model,
            contents=[prompt, *uploaded_files],
        )
        return parse_gemini_json(response.text or "")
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
        metadata = group_metadata(group, video_ids, videos_dir, round_name, group_index, seed)

        if group_path.exists() and not overwrite:
            print(f"SKIP {round_name} group {group_index:03d}: {group_path}")
            if not metadata_path.exists():
                write_json(metadata_path, metadata)
            round_outputs.append((read_json(group_path), read_json(metadata_path)))
            continue

        print(
            f"PROCESS {round_name} group {group_index:03d}: "
            + ", ".join(video_ids[path] for path in group)
        )
        result = run_comparative_group(client, group, model, fps)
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


def run_synthesis(
    client: genai.Client,
    video_path: Path,
    video_id: str,
    round1_description: dict,
    round2_description: dict,
    model: str,
    fps: float,
) -> dict:
    """
    Upload one video and synthesize a standalone description from both rounds.
    """
    uploaded_files: list[types.File] = []
    processed_paths: list[Path] = []

    try:
        uploaded_files, processed_paths = upload_processed_videos(client, [video_path], fps)
        prompt = build_synthesis_prompt(video_id, round1_description, round2_description)
        response = client.models.generate_content(
            model=model,
            contents=[prompt, *uploaded_files],
        )
        return parse_gemini_json(response.text or "")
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

    print("\nComparative pipeline complete.")


if __name__ == "__main__":
    main()
