"""Embed individual DanceVerse description fields and summarize field power."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from google import genai

from get_embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_missing_records,
    format_distribution,
    format_float,
    load_existing_embeddings,
    merge_existing_embeddings,
    percentile_from_rank,
    records_matrix,
    resolve_project_path,
    save_embeddings_file,
    validate_embeddings,
    vector_distribution_stats,
    cosine_similarity_matrix,
)


FIELD_ORDER = [
    "freeform_description",
    "body_emphasis",
    "energy",
    "foundation_cues",
    "musicality",
    "tempo_feel",
    "texture",
    "salient_differences",
]
WEIGHTED_AVERAGE_NAME = "weighted average 15/10"
WEIGHTED_AVERAGE_FIELD_WEIGHTS = {
    "freeform_description": 0.15,
    "energy": 0.15,
    "foundation_cues": 0.15,
    "body_emphasis": 0.15,
    "texture": 0.10,
    "musicality": 0.10,
    "tempo_feel": 0.10,
    "salient_differences": 0.10,
}


def display_field_name(field: str) -> str:
    """Return a readable field heading."""
    return field.replace("_", " ")


def load_json(path: Path):
    """Read JSON from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def video_id_from_round_path(path: Path, suffix: str) -> str:
    """Derive the video id from a round JSON path."""
    if path.stem.endswith(suffix):
        return path.stem[: -len(suffix)]
    return path.stem


def collect_field_records(input_dir: Path) -> list[dict]:
    """Collect one embedding record per field, video, and comparison round."""
    records = []
    for round_name, suffix in [("round1", ".r1"), ("round2", ".r2")]:
        round_dir = input_dir / round_name
        if not round_dir.exists():
            raise FileNotFoundError(f"Missing round directory: {round_dir}")

        for path in sorted(round_dir.glob("*.json")):
            if path.name.startswith("_"):
                continue

            description = load_json(path)
            if not isinstance(description, dict):
                raise ValueError(f"Expected object JSON in {path}.")

            video_id = video_id_from_round_path(path, suffix)
            for field in FIELD_ORDER:
                if field not in description:
                    raise ValueError(f"Missing field {field!r} in {path}.")

                text = str(description[field]).strip()
                records.append(
                    {
                        "embedding_id": f"{video_id}__{round_name}__{field}",
                        "video_id": video_id,
                        "round": round_name,
                        "field": field,
                        "source_json_path": str(path.relative_to(input_dir)),
                        "text_mode": "field_value",
                        "text": text,
                    }
                )

    return records


def field_records(records: list[dict], field: str) -> list[dict]:
    """Return records for one field."""
    return [record for record in records if record["field"] == field]


def round_match_stats(records: list[dict]) -> dict:
    """Return round1-vs-round2 same-video and rank diagnostics."""
    round1_records = [record for record in records if record["round"] == "round1"]
    round2_records = [record for record in records if record["round"] == "round2"]
    similarities = []
    true_match_ranks = []

    if not round1_records or not round2_records:
        return {
            "same_video_similarities": similarities,
            "round1_true_match_ranks": true_match_ranks,
        }

    sim = cosine_similarity_matrix(
        records_matrix(round1_records),
        records_matrix(round2_records),
    )
    for r1_index, r1_record in enumerate(round1_records):
        order = np.argsort(-sim[r1_index])
        ranked_indices = [int(index) for index in order]
        matching_indices = [
            index
            for index, r2_record in enumerate(round2_records)
            if r2_record["video_id"] == r1_record["video_id"]
        ]
        if not matching_indices:
            continue

        best_rank = min(ranked_indices.index(index) + 1 for index in matching_indices)
        true_match_ranks.append(best_rank)
        for r2_index in matching_indices:
            similarities.append(float(sim[r1_index, r2_index]))

    return {
        "same_video_similarities": similarities,
        "round1_true_match_ranks": true_match_ranks,
    }


def pairwise_field_stats(records: list[dict]) -> dict:
    """Return pairwise same-video and cross-video similarity distributions."""
    matrix = records_matrix(records)
    sim = cosine_similarity_matrix(matrix, matrix)
    video_ids = np.asarray([record["video_id"] for record in records])
    off_diagonal = ~np.eye(len(records), dtype=bool)
    cross_video = off_diagonal & (video_ids[:, None] != video_ids[None, :])
    same_video = off_diagonal & (video_ids[:, None] == video_ids[None, :])

    return {
        "cross_video_pairwise": vector_distribution_stats(sim[cross_video]),
        "same_video_pairwise": vector_distribution_stats(sim[same_video]),
    }


def mean_or_none(values: list[float]) -> Optional[float]:
    """Return the mean of a list, or None for an empty list."""
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=float)))


def rank_percent(ranks: list[int], limit: int) -> float:
    """Return the percent of ranks at or below a cutoff."""
    if not ranks:
        return 0.0
    return 100.0 * sum(rank <= limit for rank in ranks) / len(ranks)


def summarize_field(records: list[dict], field: str) -> dict:
    """Summarize one field's embedding behavior."""
    selected = field_records(records, field)
    return summarize_record_set(selected, field, len(selected))


def summarize_record_set(records: list[dict], name: str, record_count: int) -> dict:
    """Summarize embedding behavior for one set of records."""
    round_stats = round_match_stats(records)
    pairwise_stats = pairwise_field_stats(records)
    same_values = round_stats["same_video_similarities"]
    ranks = round_stats["round1_true_match_ranks"]
    same_summary = vector_distribution_stats(np.asarray(same_values, dtype=float))
    cross_summary = pairwise_stats["cross_video_pairwise"]
    separation = None
    if same_summary["mean"] is not None and cross_summary["mean"] is not None:
        separation = same_summary["mean"] - cross_summary["mean"]

    return {
        "field": name,
        "record_count": record_count,
        "same_video_round_match": same_summary,
        "cross_video_pairwise": cross_summary,
        "same_video_pairwise": pairwise_stats["same_video_pairwise"],
        "rank1_percent": rank_percent(ranks, 1),
        "rank5_percent": rank_percent(ranks, 5),
        "mean_separation": separation,
        "same_video_mean": mean_or_none(same_values),
    }


def unit_vector(vector: list[float]) -> np.ndarray:
    """Return a unit-normalized numpy vector."""
    array = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(array)
    if norm == 0:
        return array
    return array / norm


def build_weighted_average_records(records: list[dict]) -> list[dict]:
    """Build one weighted-average embedding record per video and round."""
    by_video_round: dict[tuple[str, str], dict[str, dict]] = {}
    for record in records:
        key = (record["video_id"], record["round"])
        by_video_round.setdefault(key, {})[record["field"]] = record

    weighted_records = []
    for video_id, round_name in sorted(by_video_round):
        field_map = by_video_round[(video_id, round_name)]
        missing_fields = [
            field for field in WEIGHTED_AVERAGE_FIELD_WEIGHTS if field not in field_map
        ]
        if missing_fields:
            raise ValueError(
                f"Missing fields for weighted average {video_id} {round_name}: "
                f"{', '.join(missing_fields)}"
            )

        embedding = None
        text_parts = []
        for field, weight in WEIGHTED_AVERAGE_FIELD_WEIGHTS.items():
            field_record = field_map[field]
            weighted_vector = weight * unit_vector(field_record["embedding"])
            embedding = weighted_vector if embedding is None else embedding + weighted_vector
            text_parts.append(f"{field}={weight:g}")

        weighted_records.append(
            {
                "embedding_id": f"{video_id}__{round_name}__weighted_average_15_10",
                "video_id": video_id,
                "round": round_name,
                "field": "weighted_average_15_10",
                "source_json_path": "weighted average of field embeddings",
                "text_mode": "weighted_field_average",
                "text": "; ".join(text_parts),
                "embedding": embedding.tolist(),
            }
        )

    return weighted_records


def write_field_summary(
    output_path: Path,
    records: list[dict],
    model: str,
    input_dir: Path,
    dimensionality: int,
    weighted_records: list[dict],
) -> None:
    """Write the requested per-field summary text."""
    summaries = [summarize_field(records, field) for field in FIELD_ORDER]
    weighted_summary = summarize_record_set(
        weighted_records,
        WEIGHTED_AVERAGE_NAME,
        len(weighted_records),
    )
    ranked = sorted(
        summaries,
        key=lambda item: (
            item["mean_separation"] is not None,
            item["mean_separation"] or -999.0,
            item["rank1_percent"],
        ),
        reverse=True,
    )
    trial_label = input_dir.name.capitalize()
    rounds = sorted({record["round"] for record in records})
    video_ids = sorted({record["video_id"] for record in records})
    expected_line = (
        f"expected records: {len(FIELD_ORDER)} fields x {len(rounds)} rounds x "
        f"{len(video_ids)} videos = {len(FIELD_ORDER) * len(rounds) * len(video_ids)}"
    )

    lines = [
        f"DanceVerse {trial_label} Field-Level Embedding Summary",
        "",
        f"embedding model: {model}",
        f"input dir: {input_dir}",
        f"number of records: {len(records)}",
        expected_line,
        f"embedding dimensionality: {dimensionality}",
        "",
        "Fields Ranked By Mean Separation",
        "same-video round1/round2 mean minus cross-video pairwise mean",
        "",
    ]

    for index, item in enumerate(ranked, start=1):
        lines.append(
            f"{index}. {display_field_name(item['field'])}: "
            f"separation {format_float(item['mean_separation'])}; "
            f"same mean {format_float(item['same_video_round_match']['mean'])}; "
            f"cross mean {format_float(item['cross_video_pairwise']['mean'])}; "
            f"rank1 {item['rank1_percent']:.2f}%; "
            f"rank<=5 {item['rank5_percent']:.2f}%"
        )

    lines.extend(
        [
            "",
            "Weighted Average 15/10",
            "----------------------",
            "",
            "With the weighting vector:",
            json.dumps(WEIGHTED_AVERAGE_FIELD_WEIGHTS, indent=2),
            "",
            "The same-video / cross-video stats are:",
            "",
            "same-video round1-vs-round2:",
            *format_distribution(weighted_summary["same_video_round_match"]),
            f"true round2 match rank 1: {weighted_summary['rank1_percent']:.2f}%",
            f"true round2 match rank <= 5: {weighted_summary['rank5_percent']:.2f}%",
            "",
            "cross-video pairwise, excluding same-video pairs:",
            *format_distribution(weighted_summary["cross_video_pairwise"]),
            "",
            (
                "mean separation "
                "(same-video round match mean minus cross-video pairwise mean): "
                f"{format_float(weighted_summary['mean_separation'])}"
            ),
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Embed each individual field from trial round descriptions."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/descriptions/trial4"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/embeddings/trial4/field_level_v0"),
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=Path("data/embeddings/trial4/trial4_all_fld_summary.txt"),
    )
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run field-level embedding analysis."""
    load_dotenv()
    args = parse_args()
    input_dir = resolve_project_path(args.input_dir)
    output_dir = resolve_project_path(args.output_dir)
    summary_path = resolve_project_path(args.summary_path)
    embeddings_path = output_dir / "field_embeddings.json"
    weighted_embeddings_path = output_dir / "weighted_average_15_10_embeddings.json"

    records = collect_field_records(input_dir)
    print(f"Collected {len(records)} field records from {input_dir}.")
    video_ids = {record["video_id"] for record in records}
    rounds = {record["round"] for record in records}
    expected_records = len(FIELD_ORDER) * len(rounds) * len(video_ids)
    if len(records) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, got {len(records)}."
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_KEY_HERE":
        raise ValueError("Set GEMINI_API_KEY in .env before running this script.")

    created_at = datetime.now(timezone.utc).isoformat()
    if embeddings_path.exists() and not args.overwrite:
        records = merge_existing_embeddings(records, load_existing_embeddings(embeddings_path))

    with genai.Client(api_key=api_key) as client:
        embed_missing_records(
            client=client,
            records=records,
            model=args.model,
            text_mode="field_value",
            output_path=embeddings_path,
            input_dir=input_dir,
            created_at=created_at,
        )

    dimensionality = validate_embeddings(records)
    weighted_records = build_weighted_average_records(records)
    save_embeddings_file(
        embeddings_path,
        records,
        args.model,
        "field_value",
        input_dir,
        created_at,
    )
    save_embeddings_file(
        weighted_embeddings_path,
        weighted_records,
        args.model,
        "weighted_field_average",
        input_dir,
        created_at,
    )
    write_field_summary(
        summary_path,
        records,
        args.model,
        input_dir,
        dimensionality,
        weighted_records,
    )
    print(f"Wrote field embeddings to {embeddings_path}")
    print(f"Wrote weighted-average embeddings to {weighted_embeddings_path}")
    print(f"Wrote field summary to {summary_path}")


if __name__ == "__main__":
    main()
