from pathlib import Path

import pandas as pd


SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def build_metadata(video_root, output_csv) -> pd.DataFrame:
    video_root = Path(video_root)
    output_csv = Path(output_csv)

    rows = []
    for path in video_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            rows.append(
                {
                    "filepath": str(path.resolve()),
                    "filename": path.name,
                    "stem": path.stem,
                    "parent_folder": path.parent.name,
                }
            )

    df = pd.DataFrame(rows, columns=["filepath", "filename", "stem", "parent_folder"])
    df = df.sort_values("filepath").reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(df.head())
    print(f"Total videos found: {len(df)}")

    return df


if __name__ == "__main__":
    build_metadata("data/videos", "data/metadata.csv")

