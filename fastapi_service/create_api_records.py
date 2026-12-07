"""
Create indexed API-record CSV copies from raw WEC datasets.

Raw source files remain unchanged.
Each API-record file gets a stable integer record_id column:

1, 2, 3, 4, ...
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
API_RECORDS_DIR = BASE_DIR / "data" / "api_records"

API_RECORDS_DIR.mkdir(parents=True, exist_ok=True)


DATASETS = {
    49: {
        "source_file": RAW_DATA_DIR / "df_49_featured.csv",
        "output_file": API_RECORDS_DIR / "df_49_api_records.csv",
    },
    100: {
        "source_file": RAW_DATA_DIR / "df_100_featured.csv",
        "output_file": API_RECORDS_DIR / "df_100_api_records.csv",
    },
}


def create_indexed_api_copy(wec_count: int, source_file: Path, output_file: Path):
    """Create one API CSV copy with record_id as the first integer column."""

    if not source_file.is_file():
        raise FileNotFoundError(f"Source dataset not found: {source_file}")

    # Safety: do not silently overwrite an existing API-record file.
    if output_file.exists():
        raise FileExistsError(
            f"{output_file.name} already exists. "
            "Do not recreate it after CRUD records have been added."
        )

    df = pd.read_csv(source_file)

    if df.empty:
        raise ValueError(f"{source_file.name} has no rows.")

    if "record_id" in df.columns:
        raise ValueError(
            f"{source_file.name} already contains record_id. "
            "Raw training files should not contain API IDs."
        )

    # Insert integer IDs: 1, 2, 3, ...
    df.insert(0, "record_id", range(1, len(df) + 1))

    # Temporary file prevents an incomplete output if saving fails.
    temporary_file = output_file.with_suffix(".tmp.csv")

    df.to_csv(temporary_file, index=False)
    temporary_file.replace(output_file)

    print(f"\n{wec_count}-WEC API records created")
    print(f"File: {output_file}")
    print(f"Rows: {len(df):,}")
    print(f"record_id range: 1 to {len(df):,}")
    print(f"Columns: {len(df.columns):,}")


def main():
    for wec_count, config in DATASETS.items():
        create_indexed_api_copy(
            wec_count=wec_count,
            source_file=config["source_file"],
            output_file=config["output_file"],
        )

    print("\nAPI record CSV creation completed successfully.")


if __name__ == "__main__":
    main()