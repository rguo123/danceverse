"""Print comparison-round and final structured descriptions for one video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


DEFAULT_INDEX_PATH = Path("data/descriptions/index.json")


def resolve_project_path(path: Path) -> Path:
    """
    Resolve relative paths from the project root.
    """
    if path.is_absolute():
        return path

    project_root = Path(__file__).resolve().parent
    return (project_root / path).resolve()


def read_json(path: Path) -> dict:
    """
    Read a JSON file into a dictionary.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def pretty_json(data: dict) -> str:
    """
    Render JSON with stable, readable formatting.
    """
    return json.dumps(data, indent=2, ensure_ascii=False)


def find_matching_video_id(query: str, index_data: dict) -> str:
    """
    Match a video_id exactly first, then by case-insensitive substring.
    """
    if query in index_data:
        return query

    query_lower = query.lower()
    matches = [
        video_id
        for video_id, video_info in index_data.items()
        if query_lower in video_id.lower()
        or query_lower in Path(video_info["filepath"]).stem.lower()
    ]

    if not matches:
        raise ValueError(
            f"No video_id or filename stem matched '{query}'. "
            "Check data/descriptions/index.json for available IDs."
        )

    if len(matches) > 1:
        match_list = "\n".join(f"- {video_id}" for video_id in sorted(matches))
        raise ValueError(
            f"Multiple video_ids matched '{query}':\n{match_list}\n\n"
            "Please rerun with a more specific query."
        )

    return matches[0]


def print_section(title: str, content: str) -> None:
    """
    Print a named section with a blank line after it.
    """
    print(title)
    print(content)
    print()


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Show all descriptions associated with one Danceverse video."
    )
    parser.add_argument("query", help="Video ID, filename stem, or partial match.")
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="Path to data/descriptions/index.json.",
    )
    return parser.parse_args()


def main() -> int:
    """
    Load and print all descriptions for one video.
    """
    args = parse_args()
    index_path = resolve_project_path(args.index)
    output_dir = index_path.parent

    if not index_path.exists():
        print(f"Index file not found: {index_path}", file=sys.stderr)
        return 1

    try:
        index_data = read_json(index_path)
        video_id = find_matching_video_id(args.query, index_data)
        video_info = index_data[video_id]

        round1_description = read_json(output_dir / video_info["round1_description_path"])
        round2_description = read_json(output_dir / video_info["round2_description_path"])
        final_description_relative_path = video_info.get(
            "final_structured_description_path",
            video_info.get("final_description_path"),
        )
        if not final_description_relative_path:
            raise ValueError(f"No final description path found for {video_id}.")

        final_description = read_json(output_dir / final_description_relative_path)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print_section("VIDEO ID", video_id)
    print_section("FILEPATH", video_info["filepath"])
    print_section("ROUND 1 COMPARISON DESCRIPTION", pretty_json(round1_description))
    print_section("ROUND 2 COMPARISON DESCRIPTION", pretty_json(round2_description))
    print_section("FINAL STRUCTURED DESCRIPTION", pretty_json(final_description))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
