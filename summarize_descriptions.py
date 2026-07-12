"""Summarize DanceVerse round descriptions into embedding-friendly prose."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from get_descriptions import (
    PROMPTS_DIR,
    json_generation_config,
    latest_prompt_template_path,
    parse_response_json,
    retry_transient_api_call,
)


DEFAULT_SUMMARY_MODEL = "gemini-2.5-flash"
SUMMARY_PROMPT_NAME = "summary"


def resolve_project_path(path: Path) -> Path:
    """Resolve relative paths from the project root."""
    if path.is_absolute():
        return path

    project_root = Path(__file__).resolve().parent
    return (project_root / path).resolve()


def read_json(path: Path) -> dict:
    """Read a JSON file into a dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    """Write pretty JSON, creating parent folders first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def build_summary_prompt(description_json: dict, prompt_path: Path) -> str:
    """Fill the summary prompt with one structured description JSON."""
    template = prompt_path.read_text(encoding="utf-8").strip()
    if not template:
        raise ValueError(f"Summary prompt is empty: {prompt_path}")

    return template.format(
        description_json=json.dumps(description_json, indent=2, ensure_ascii=False)
    )


def collect_description_paths(
    input_dir: Path,
    round1_dir: str,
    round2_dir: str,
) -> list[tuple[str, Path]]:
    """Collect round1 and round2 JSON description paths."""
    paths: list[tuple[str, Path]] = []
    for round_name, round_dir_name in [("round1", round1_dir), ("round2", round2_dir)]:
        round_dir = input_dir / round_dir_name
        if not round_dir.exists():
            print(f"Warning: round directory not found: {round_dir}", file=sys.stderr)
            continue

        for path in sorted(round_dir.rglob("*.json")):
            if path.name.startswith("_"):
                continue
            paths.append((round_name, path))

    return paths


def output_path_for(
    source_path: Path,
    input_dir: Path,
    output_dir: Path,
) -> Path:
    """Preserve round folders and filenames under the summary output directory."""
    return output_dir / source_path.relative_to(input_dir)


def summarize_one_description(
    client: genai.Client,
    source_path: Path,
    output_path: Path,
    prompt_path: Path,
    model: str,
) -> None:
    """Summarize one description JSON and save the embedding_summary JSON."""
    prompt = build_summary_prompt(read_json(source_path), prompt_path)
    raw_response_path = output_path.with_suffix(".raw_response.txt")
    response = retry_transient_api_call(
        f"summarizing {source_path.name}",
        lambda: client.models.generate_content(
            model=model,
            contents=[prompt],
            config=json_generation_config(),
        ),
    )
    summary = parse_response_json(response.text or "", raw_response_path)
    if not isinstance(summary.get("embedding_summary"), str):
        raise ValueError(f"Summary response missing embedding_summary: {source_path}")

    write_json(output_path, summary)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    default_model = os.getenv("SUMMARY_MODEL", DEFAULT_SUMMARY_MODEL)
    parser = argparse.ArgumentParser(
        description="Summarize DanceVerse round description JSON files."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/descriptions"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--round1-dir", default="round1")
    parser.add_argument("--round2-dir", default="round2")
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the summary prompt across round1 and round2 descriptions."""
    load_dotenv()
    args = parse_args()
    input_dir = resolve_project_path(args.input_dir)
    output_dir = resolve_project_path(args.output_dir or (input_dir / "summaries_v0"))
    prompt_path = latest_prompt_template_path(SUMMARY_PROMPT_NAME)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_KEY_HERE":
        raise ValueError("Set GEMINI_API_KEY in .env before running this script.")

    paths = collect_description_paths(input_dir, args.round1_dir, args.round2_dir)
    if args.max_records is not None:
        paths = paths[: args.max_records]

    print(f"Summary prompt: {prompt_path.relative_to(PROMPTS_DIR.parent.parent)}")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Collected {len(paths)} round description files.")

    created = 0
    skipped = 0
    started_at = datetime.now(timezone.utc).isoformat()
    with genai.Client(api_key=api_key) as client:
        for index, (_round_name, source_path) in enumerate(paths, start=1):
            destination = output_path_for(source_path, input_dir, output_dir)
            if destination.exists() and not args.overwrite:
                skipped += 1
                print(f"SKIP {index}/{len(paths)} {destination.relative_to(output_dir)}")
                continue

            print(f"PROCESS {index}/{len(paths)} {source_path.relative_to(input_dir)}")
            summarize_one_description(
                client=client,
                source_path=source_path,
                output_path=destination,
                prompt_path=prompt_path,
                model=args.model,
            )
            created += 1

    write_json(
        output_dir / "_summary_run.json",
        {
            "created_at": started_at,
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
            "summary_prompt": prompt_path.name,
            "model": args.model,
            "created": created,
            "skipped": skipped,
            "total": len(paths),
        },
    )
    print(f"Done. Created {created}, skipped {skipped}.")


if __name__ == "__main__":
    main()
