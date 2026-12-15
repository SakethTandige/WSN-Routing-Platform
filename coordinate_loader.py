
from pathlib import Path
import pandas as pd

DATA_FILE = Path("data/mote_locs.txt")


def load_coordinates():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Coordinate file not found: {DATA_FILE.resolve()}\n"
            "Download mote_locs.txt and place it inside the data folder."
        )

    locations = pd.read_csv(
        DATA_FILE,
        sep=r"\s+",
        header=None,
        names=["moteid", "x", "y"],
        comment="#"
    )

    if locations.empty:
        raise ValueError("The coordinate file is empty.")

    locations = locations.apply(pd.to_numeric, errors="coerce")
    locations = locations.dropna()

    if locations["moteid"].duplicated().any():
        raise ValueError("Duplicate sensor IDs found.")

    print("\nSENSOR COORDINATES")
    print("=" * 40)
    print(locations.to_string(index=False))
    print(f"\nTotal sensors with coordinates: {len(locations)}")

    output_dir = Path("processed_data")
    output_dir.mkdir(exist_ok=True)
    locations.to_csv(
        output_dir / "sensor_coordinates.csv",
        index=False
    )

    print("Saved: processed_data/sensor_coordinates.csv")

    return locations


if __name__ == "__main__":
    load_coordinates()
