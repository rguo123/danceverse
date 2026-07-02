"""Embed DanceVerse round descriptions and compare round1/round2 agreement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, TypeVar

import numpy as np
from dotenv import load_dotenv
from google import genai


DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

# Change this project default to choose what text gets embedded.
# Options:
# - "direct_json": embed stable pretty-printed JSON, including field names.
# - "concatenated_values": embed only field values joined into one paragraph.
DEFAULT_TEXT_MODE = "concatenated_values"

DEFAULT_OUTPUT_DIRS = {
    "direct_json": Path("data/embeddings/descriptions_direct_json_v0"),
    "concatenated_values": Path("data/embeddings/descriptions_concatenated_values_v0"),
}
DESCRIPTION_FIELD_ORDER = [
    "body_emphasis",
    "texture",
    "musicality",
    "energy",
    "foundation_cues",
    "tempo_feel",
    "salient_differences",
    "salient_characteristics",
    "freeform_description",
]
TRANSIENT_API_ATTEMPTS = 3
TRANSIENT_API_BACKOFF_SECONDS = 10
BATCH_SIZE = 32

T = TypeVar("T")


def load_json(path: Path) -> dict:
    """Read a JSON file into a dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    """Write pretty JSON, creating parent folders first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def stable_json_text(data: dict) -> str:
    """
    Serialize the description JSON exactly as it will be sent to the embedder.
    """
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False)


def concatenated_values_text(data: dict) -> str:
    """
    Join description field values into one paragraph without JSON keys.
    """
    values = []
    for field in DESCRIPTION_FIELD_ORDER:
        value = data.get(field)
        if value is None:
            continue

        text = str(value).strip()
        if text:
            values.append(text)

    return " ".join(values)


def embedding_text(data: dict, text_mode: str) -> str:
    """
    Build the exact text sent to the embedding model.
    """
    if text_mode == "direct_json":
        return stable_json_text(data)
    if text_mode == "concatenated_values":
        return concatenated_values_text(data)

    raise ValueError(f"Unsupported text mode: {text_mode}")


def resolve_project_path(path: Path) -> Path:
    """Resolve relative paths from the project root."""
    if path.is_absolute():
        return path

    project_root = Path(__file__).resolve().parent
    return (project_root / path).resolve()


def video_id_from_path(path: Path, round_suffix: str) -> str:
    """
    Derive video_id from a filename stem by removing the expected round suffix.
    """
    stem = path.stem
    if stem.endswith(round_suffix):
        return stem[: -len(round_suffix)]

    return stem


def short_stable_suffix(text: str) -> str:
    """Return a short deterministic suffix for duplicate embedding IDs."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def collect_round_records(
    input_dir: Path,
    round_dir_name: str,
    round_name: str,
    round_suffix: str,
    text_mode: str,
) -> list[dict]:
    """Collect description JSON records for one round."""
    round_dir = input_dir / round_dir_name
    if not round_dir.exists():
        print(f"Warning: round directory not found: {round_dir}", file=sys.stderr)
        return []

    records = []
    seen_video_ids: dict[str, int] = {}
    duplicate_counts: dict[str, int] = {}

    for path in sorted(round_dir.rglob("*.json")):
        if path.name.startswith("_"):
            continue

        relative_path = path.relative_to(input_dir)
        if not path.stem.endswith(round_suffix):
            print(
                f"Warning: {relative_path} does not end with expected suffix "
                f"{round_suffix!r}; using {path.stem!r} as video_id.",
                file=sys.stderr,
            )

        video_id = video_id_from_path(path, round_suffix)
        description_json = load_json(path)
        text = embedding_text(description_json, text_mode)
        embedding_id = f"{video_id}__{round_name}"

        seen_video_ids[video_id] = seen_video_ids.get(video_id, 0) + 1
        if seen_video_ids[video_id] > 1:
            duplicate_counts[video_id] = duplicate_counts.get(video_id, 1) + 1
            suffix = short_stable_suffix(str(relative_path))
            embedding_id = f"{embedding_id}__{suffix}"
            print(
                f"Warning: duplicate video_id {video_id!r} in {round_name}; "
                f"using embedding_id {embedding_id!r}.",
                file=sys.stderr,
            )

        records.append(
            {
                "embedding_id": embedding_id,
                "video_id": video_id,
                "round": round_name,
                "source_json_path": str(relative_path),
                "text_mode": text_mode,
                "text": text,
            }
        )

    return records


def collect_records(
    input_dir: Path,
    round1_dir: str,
    round2_dir: str,
    round1_suffix: str,
    round2_suffix: str,
    text_mode: str,
) -> list[dict]:
    """Collect round1 and round2 description records."""
    return [
        *collect_round_records(input_dir, round1_dir, "round1", round1_suffix, text_mode),
        *collect_round_records(input_dir, round2_dir, "round2", round2_suffix, text_mode),
    ]


def load_existing_embeddings(path: Path) -> dict:
    """Return existing embedded records keyed by embedding_id."""
    if not path.exists():
        return {}

    data = load_json(path)
    existing = {}
    for record in data.get("records", []):
        embedding = record.get("embedding")
        if isinstance(record.get("embedding_id"), str) and embedding is not None:
            existing[record["embedding_id"]] = record

    return existing


def is_transient_api_error(error: Exception) -> bool:
    """Return true for API failures worth retrying."""
    status_code = getattr(error, "status_code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True

    text = str(error)
    return any(
        marker in text
        for marker in [
            "429",
            "500",
            "502",
            "503",
            "504",
            "RESOURCE_EXHAUSTED",
            "Internal error",
            "Service Unavailable",
            "timeout",
            "timed out",
        ]
    )


def retry_transient_api_call(label: str, operation: Callable[[], T]) -> T:
    """Retry transient embedding API failures with exponential backoff."""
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

            sleep_seconds = TRANSIENT_API_BACKOFF_SECONDS * (2 ** (attempt - 1))
            print(
                f"Warning: transient API error during {label} "
                f"(attempt {attempt}/{TRANSIENT_API_ATTEMPTS}): {error}. "
                f"Retrying in {sleep_seconds}s.",
                file=sys.stderr,
            )
            time.sleep(sleep_seconds)

    raise RuntimeError(
        f"Embedding API failed during {label} after "
        f"{TRANSIENT_API_ATTEMPTS} attempts."
    ) from last_error


def vector_from_candidate(candidate) -> Optional[list[float]]:
    """Extract one vector from a possible SDK embedding object/dict/list."""
    if candidate is None:
        return None

    if isinstance(candidate, list):
        if all(isinstance(value, (int, float)) for value in candidate):
            return [float(value) for value in candidate]
        return None

    if isinstance(candidate, dict):
        for key in ("values", "embedding"):
            vector = vector_from_candidate(candidate.get(key))
            if vector is not None:
                return vector
        return None

    for attr in ("values", "embedding"):
        if hasattr(candidate, attr):
            vector = vector_from_candidate(getattr(candidate, attr))
            if vector is not None:
                return vector

    return None


def extract_embedding_vectors(response) -> list[list[float]]:
    """
    Extract embedding vectors from GenAI SDK responses across response shapes.
    """
    candidates = []

    if hasattr(response, "embeddings"):
        embeddings = getattr(response, "embeddings")
        if embeddings is not None:
            candidates.extend(list(embeddings))

    if hasattr(response, "embedding"):
        candidates.append(getattr(response, "embedding"))

    if isinstance(response, dict):
        for key in ("embeddings", "embedding"):
            value = response.get(key)
            if isinstance(value, list):
                candidates.extend(value)
            elif value is not None:
                candidates.append(value)

    vector = vector_from_candidate(response)
    if vector is not None:
        return [vector]

    vectors = []
    for candidate in candidates:
        vector = vector_from_candidate(candidate)
        if vector is not None:
            vectors.append(vector)

    if not vectors:
        raise ValueError(f"Could not extract embedding vectors from response: {response!r}")

    return vectors


def embed_texts(client, texts: list[str], model: str) -> list[list[float]]:
    """
    Embed texts, trying SDK batch support first and falling back to one at a time.
    """
    if not texts:
        return []

    try:
        response = retry_transient_api_call(
            f"embedding batch of {len(texts)} texts",
            lambda: client.models.embed_content(model=model, contents=texts),
        )
        vectors = extract_embedding_vectors(response)
        if len(vectors) != len(texts):
            raise ValueError(
                f"Batch returned {len(vectors)} embeddings for {len(texts)} texts."
            )
        return vectors
    except Exception as error:
        print(
            f"Warning: batch embedding failed; falling back to single-text calls: {error}",
            file=sys.stderr,
        )

    vectors = []
    for index, text in enumerate(texts, start=1):
        response = retry_transient_api_call(
            f"embedding text {index}/{len(texts)}",
            lambda: client.models.embed_content(model=model, contents=text),
        )
        extracted = extract_embedding_vectors(response)
        if len(extracted) != 1:
            raise ValueError(
                f"Expected one embedding for one text, got {len(extracted)}."
            )
        vectors.append(extracted[0])

    return vectors


def validate_embeddings(records: list[dict]) -> int:
    """Validate embedding vectors and return dimensionality."""
    dimensions = set()
    for record in records:
        embedding = record.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError(f"Missing embedding for {record['embedding_id']}.")
        if not all(isinstance(value, (int, float)) for value in embedding):
            raise ValueError(f"Non-numeric embedding in {record['embedding_id']}.")
        record["embedding"] = [float(value) for value in embedding]
        dimensions.add(len(record["embedding"]))

    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent embedding dimensions: {sorted(dimensions)}")

    return dimensions.pop()


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    Normalize vectors so cosine similarity becomes a dot product.

    Cosine similarity compares whether two vectors point in similar directions,
    regardless of their raw length.
    """
    matrix = np.nan_to_num(np.asarray(matrix, dtype=np.float64), copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return pairwise cosine similarities between two embedding matrices."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        similarities = normalize_matrix(a) @ normalize_matrix(b).T
    return np.nan_to_num(similarities, nan=0.0, posinf=0.0, neginf=0.0)


def records_matrix(records: list[dict]) -> np.ndarray:
    """Convert record embeddings to a numpy matrix."""
    return np.asarray([record["embedding"] for record in records], dtype=float)


def percentile_from_rank(rank: int, num_candidates: int) -> float:
    """Return how high a match ranked, as a percentile where 100 is best."""
    if num_candidates <= 1:
        return 100.0
    return 100.0 * (num_candidates - rank) / (num_candidates - 1)


def write_same_video_similarity(records: list[dict], output_path: Path) -> dict:
    """
    Write round1-vs-round2 same-video diagnostics and return summary stats.

    This script checks whether two independently generated descriptions of the
    same video land near each other in embedding space.
    """
    round1_records = [record for record in records if record["round"] == "round1"]
    round2_records = [record for record in records if record["round"] == "round2"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    similarities = []
    best_true_match_ranks = []

    if round1_records and round2_records:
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
            matching_ranks = []

            for r2_index in matching_indices:
                rank = ranked_indices.index(r2_index) + 1
                matching_ranks.append(rank)
                cosine = float(sim[r1_index, r2_index])
                similarities.append(cosine)

                rows.append(
                    {
                        "video_id": r1_record["video_id"],
                        "round1_embedding_id": r1_record["embedding_id"],
                        "round2_embedding_id": round2_records[r2_index]["embedding_id"],
                        "cosine_similarity": f"{cosine:.10f}",
                        "rank_of_true_round2_match": rank,
                        "num_round2_candidates": len(round2_records),
                        "true_match_percentile": f"{percentile_from_rank(rank, len(round2_records)):.6f}",
                    }
                )
            if matching_ranks:
                best_true_match_ranks.append(min(matching_ranks))

    fieldnames = [
        "video_id",
        "round1_embedding_id",
        "round2_embedding_id",
        "cosine_similarity",
        "rank_of_true_round2_match",
        "num_round2_candidates",
        "true_match_percentile",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "same_video_similarities": similarities,
        "round1_true_match_ranks": best_true_match_ranks,
        "num_same_video_pairs": len(rows),
    }


def write_nearest_neighbors(
    records: list[dict],
    output_path: Path,
    top_k: int = 10,
) -> None:
    """Write top-k nearest neighbors for every embedding record."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sim = cosine_similarity_matrix(records_matrix(records), records_matrix(records))

    fieldnames = [
        "query_embedding_id",
        "query_video_id",
        "query_round",
        "neighbor_rank",
        "neighbor_embedding_id",
        "neighbor_video_id",
        "neighbor_round",
        "same_video",
        "cosine_similarity",
    ]
    rows = []
    for query_index, query_record in enumerate(records):
        order = np.argsort(-sim[query_index])
        neighbor_rank = 0
        for neighbor_index in order:
            neighbor_index = int(neighbor_index)
            if neighbor_index == query_index:
                continue

            neighbor = records[neighbor_index]
            neighbor_rank += 1
            rows.append(
                {
                    "query_embedding_id": query_record["embedding_id"],
                    "query_video_id": query_record["video_id"],
                    "query_round": query_record["round"],
                    "neighbor_rank": neighbor_rank,
                    "neighbor_embedding_id": neighbor["embedding_id"],
                    "neighbor_video_id": neighbor["video_id"],
                    "neighbor_round": neighbor["round"],
                    "same_video": query_record["video_id"] == neighbor["video_id"],
                    "cosine_similarity": f"{float(sim[query_index, neighbor_index]):.10f}",
                }
            )
            if neighbor_rank == top_k:
                break

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_readable_neighbors(
    records: list[dict],
    output_path: Path,
    top_k: int = 10,
) -> None:
    """
    Write a human-readable nearest-neighbor list for each description embedding.

    This preserves round1 and round2 separately so the diagnostic question stays
    visible: does a video's round1 description land near its round2 description?
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sim = cosine_similarity_matrix(records_matrix(records), records_matrix(records))

    lines = [
        "DanceVerse Nearest Description Embeddings",
        "",
        "Each line keeps round1 and round2 separate. A same-video neighbor is marked with *.",
        "",
    ]
    for query_index, query in enumerate(records):
        order = np.argsort(-sim[query_index])
        neighbors = []
        for neighbor_index in order:
            neighbor_index = int(neighbor_index)
            if neighbor_index == query_index:
                continue

            neighbor = records[neighbor_index]
            same_video_marker = "*" if neighbor["video_id"] == query["video_id"] else ""
            neighbors.append(
                f"{neighbor['embedding_id']}{same_video_marker} "
                f"({float(sim[query_index, neighbor_index]):.4f})"
            )
            if len(neighbors) == top_k:
                break

        lines.append(f"{query['embedding_id']}: {', '.join(neighbors)}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_float(value: Optional[float]) -> str:
    """Format optional floats for the text summary."""
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.6f}"


def write_summary(
    records: list[dict],
    output_path: Path,
    model: str,
    text_mode: str,
    input_dir: Path,
    dimensionality: int,
    same_video_stats: dict,
) -> None:
    """Write a compact text report for the embedding diagnostic."""
    round1_records = [record for record in records if record["round"] == "round1"]
    round2_records = [record for record in records if record["round"] == "round2"]
    round1_video_ids = {record["video_id"] for record in round1_records}
    round2_video_ids = {record["video_id"] for record in round2_records}
    all_video_ids = round1_video_ids | round2_video_ids
    videos_with_both = round1_video_ids & round2_video_ids
    missing_round1 = sorted(round2_video_ids - round1_video_ids)
    missing_round2 = sorted(round1_video_ids - round2_video_ids)

    similarities = np.asarray(same_video_stats["same_video_similarities"], dtype=float)
    if len(similarities):
        mean_similarity = float(np.mean(similarities))
        median_similarity = float(np.median(similarities))
        min_similarity = float(np.min(similarities))
        max_similarity = float(np.max(similarities))
    else:
        mean_similarity = median_similarity = min_similarity = max_similarity = None

    true_match_ranks = same_video_stats["round1_true_match_ranks"]
    rank1_percent = (
        100.0 * sum(rank == 1 for rank in true_match_ranks) / len(true_match_ranks)
        if true_match_ranks
        else 0.0
    )
    rank5_percent = (
        100.0 * sum(rank <= 5 for rank in true_match_ranks) / len(true_match_ranks)
        if true_match_ranks
        else 0.0
    )

    lines = [
        "DanceVerse Embedding Diagnostic",
        "",
        f"embedding model: {model}",
        f"text mode: {text_mode}",
        f"input dir: {input_dir}",
        f"number of records: {len(records)}",
        f"number of round1 records: {len(round1_records)}",
        f"number of round2 records: {len(round2_records)}",
        f"number of unique videos: {len(all_video_ids)}",
        f"number of videos with both round1 and round2: {len(videos_with_both)}",
        f"embedding dimensionality: {dimensionality}",
        "",
        "same-video round1-vs-round2 cosine similarity:",
        f"mean: {format_float(mean_similarity)}",
        f"median: {format_float(median_similarity)}",
        f"min: {format_float(min_similarity)}",
        f"max: {format_float(max_similarity)}",
        "",
        f"true round2 match rank 1: {rank1_percent:.2f}%",
        f"true round2 match rank <= 5: {rank5_percent:.2f}%",
        "",
        "videos missing round1:",
        *(f"- {video_id}" for video_id in missing_round1),
        "none" if not missing_round1 else "",
        "",
        "videos missing round2:",
        *(f"- {video_id}" for video_id in missing_round2),
        "none" if not missing_round2 else "",
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(line for line in lines if line != ""), encoding="utf-8")


def merge_existing_embeddings(records: list[dict], existing_records: dict) -> list[dict]:
    """Copy existing embeddings onto matching records."""
    merged = []
    for record in records:
        existing = existing_records.get(record["embedding_id"])
        if existing is not None and "embedding" in existing:
            merged_record = dict(record)
            merged_record["embedding"] = existing["embedding"]
            merged.append(merged_record)
        else:
            merged.append(record)
    return merged


def save_embeddings_file(
    output_path: Path,
    records: list[dict],
    model: str,
    text_mode: str,
    input_dir: Path,
    created_at: str,
) -> None:
    """Save embeddings and metadata incrementally."""
    write_json(
        output_path,
        {
            "model": model,
            "created_at": created_at,
            "input_dir": str(input_dir),
            "text_mode": text_mode,
            "records": records,
        },
    )


def embed_missing_records(
    client,
    records: list[dict],
    model: str,
    text_mode: str,
    output_path: Path,
    input_dir: Path,
    created_at: str,
) -> None:
    """
    Embed missing records in batches and save after every successful batch.

    An embedding is a numeric vector representing the semantic content of text.
    Here the text is the raw, stable JSON serialization of each description.
    """
    missing_indices = [
        index for index, record in enumerate(records) if "embedding" not in record
    ]
    if not missing_indices:
        print("All embeddings already exist; reusing cached output.")
        return

    print(f"Embedding {len(missing_indices)} missing records.")
    for start in range(0, len(missing_indices), BATCH_SIZE):
        batch_indices = missing_indices[start : start + BATCH_SIZE]
        texts = [records[index]["text"] for index in batch_indices]
        vectors = embed_texts(client, texts, model)
        for record_index, vector in zip(batch_indices, vectors):
            records[record_index]["embedding"] = vector

        save_embeddings_file(output_path, records, model, text_mode, input_dir, created_at)
        print(
            f"Saved progress: {min(start + BATCH_SIZE, len(missing_indices))}/"
            f"{len(missing_indices)} newly embedded records."
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    default_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    parser = argparse.ArgumentParser(
        description=(
            "Embed raw DanceVerse round-description JSON files and check "
            "round1/round2 same-video similarity."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/descriptions"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to a text-mode-specific folder under data/embeddings.",
    )
    parser.add_argument(
        "--text-mode",
        choices=sorted(DEFAULT_OUTPUT_DIRS),
        default=DEFAULT_TEXT_MODE,
        help="direct_json embeds stable JSON; concatenated_values embeds only JSON values joined as a paragraph.",
    )
    parser.add_argument("--round1-dir", default="round1")
    parser.add_argument("--round2-dir", default="round2")
    parser.add_argument("--round1-suffix", default=".r1")
    parser.add_argument("--round2-suffix", default=".r2")
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the direct-JSON embedding diagnostic."""
    load_dotenv()
    args = parse_args()
    input_dir = resolve_project_path(args.input_dir)
    output_dir = resolve_project_path(args.output_dir or DEFAULT_OUTPUT_DIRS[args.text_mode])
    embeddings_path = output_dir / "embeddings.json"

    records = collect_records(
        input_dir=input_dir,
        round1_dir=args.round1_dir,
        round2_dir=args.round2_dir,
        round1_suffix=args.round1_suffix,
        round2_suffix=args.round2_suffix,
        text_mode=args.text_mode,
    )
    if args.max_records is not None:
        records = records[: args.max_records]

    print(f"Collected {len(records)} records from {input_dir}.")
    if not records:
        raise ValueError("No JSON description records found.")

    if args.dry_run:
        print(json.dumps(records, indent=2, ensure_ascii=False))
        return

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
            text_mode=args.text_mode,
            output_path=embeddings_path,
            input_dir=input_dir,
            created_at=created_at,
        )

    dimensionality = validate_embeddings(records)
    save_embeddings_file(
        embeddings_path,
        records,
        args.model,
        args.text_mode,
        input_dir,
        created_at,
    )

    same_video_stats = write_same_video_similarity(
        records,
        output_dir / "same_video_similarity.csv",
    )
    write_nearest_neighbors(records, output_dir / "nearest_neighbors.csv", top_k=10)
    write_readable_neighbors(records, output_dir / "description_neighbors.txt", top_k=10)
    write_summary(
        records=records,
        output_path=output_dir / "summary.txt",
        model=args.model,
        text_mode=args.text_mode,
        input_dir=input_dir,
        dimensionality=dimensionality,
        same_video_stats=same_video_stats,
    )
    print(f"Wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
