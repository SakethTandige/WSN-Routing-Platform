
from pathlib import Path
import pandas as pd


DATA_FILE = Path("data/data.txt")

COLUMNS = [
    "date",
    "time",
    "epoch",
    "moteid",
    "temperature",
    "humidity",
    "light",
    "voltage",
]


def load_dataset(file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path.resolve()}"
        )

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
        on_bad_lines="error",
    )

    if df.empty:
        raise ValueError("The dataset contains no records.")

    df["timestamp"] = pd.to_datetime(
        df["date"] + " " + df["time"],
        errors="coerce",
    )

    numeric_columns = [
        "epoch",
        "moteid",
        "temperature",
        "humidity",
        "light",
        "voltage",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    invalid_timestamps = df["timestamp"].isna().sum()
    missing_values = df.isna().sum()

    print("\nINTEL BERKELEY DATASET REPORT")
    print("=" * 45)

    print(f"Total records: {len(df):,}")
    print(f"Unique sensor IDs: {df['moteid'].nunique()}")
    print(f"Invalid timestamps: {invalid_timestamps}")

    print("\nDate range:")
    print(df["timestamp"].min())
    print(df["timestamp"].max())

    print("\nMissing or invalid values by column:")
    print(missing_values.to_string())

    print("\nSensor IDs:")
    print(sorted(df["moteid"].dropna().unique().tolist()))

    print("\nNumerical summary:")
    print(
        df[
            [
                "temperature",
                "humidity",
                "light",
                "voltage",
            ]
        ].describe().round(3).to_string()
    )

    output_dir = Path("processed_data")
    output_dir.mkdir(exist_ok=True)

    df.to_csv(
        output_dir / "intel_berkeley_cleaned.csv",
        index=False,
    )

    print(
        "\nCleaned dataset saved to "
        "processed_data/intel_berkeley_cleaned.csv"
    )

    return df


if __name__ == "__main__":
    dataset = load_dataset(DATA_FILE)
