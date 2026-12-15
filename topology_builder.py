
from pathlib import Path
import pandas as pd
import numpy as np

DATA_FILE = Path("processed_data/intel_berkeley_cleaned.csv")
LOCATION_FILE = Path("processed_data/sensor_coordinates.csv")


def build_topology():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing file: {DATA_FILE.resolve()}")

    if not LOCATION_FILE.exists():
        raise FileNotFoundError(
            f"Missing file: {LOCATION_FILE.resolve()}\n"
            "Run coordinate_loader.py first."
        )

    readings = pd.read_csv(DATA_FILE, usecols=["moteid"])
    locations = pd.read_csv(LOCATION_FILE)

    readings["moteid"] = pd.to_numeric(readings["moteid"], errors="coerce")
    locations["moteid"] = pd.to_numeric(locations["moteid"], errors="coerce")

    reading_ids = set(readings["moteid"].dropna().unique())
    location_ids = set(locations["moteid"].dropna().unique())

    matched_ids = sorted(reading_ids & location_ids)
    readings_without_location = sorted(reading_ids - location_ids)
    locations_without_readings = sorted(location_ids - reading_ids)

    print("\nTOPOLOGY VALIDATION")
    print("=" * 45)
    print(f"Unique sensor IDs in readings: {len(reading_ids)}")
    print(f"Unique sensor IDs with coordinates: {len(location_ids)}")
    print(f"Matching sensor IDs: {len(matched_ids)}")
    print(f"Reading IDs without coordinates: {readings_without_location}")
    print(f"Coordinate IDs without readings: {locations_without_readings}")

    nodes = locations[locations["moteid"].isin(matched_ids)].copy()
    nodes = nodes.dropna(subset=["x", "y"])

    if nodes.empty:
        raise ValueError("No matching sensors have valid coordinates.")

    coordinates = nodes[["x", "y"]].to_numpy(dtype=float)
    difference = coordinates[:, None, :] - coordinates[None, :, :]
    distances = np.sqrt((difference ** 2).sum(axis=2))

    distance_df = pd.DataFrame(
        distances,
        index=nodes["moteid"].astype(int),
        columns=nodes["moteid"].astype(int)
    )
    distance_df.index.name = "moteid"

    output_dir = Path("processed_data")
    output_dir.mkdir(exist_ok=True)

    nodes.to_csv(output_dir / "topology_nodes.csv", index=False)
    distance_df.to_csv(output_dir / "sensor_distances.csv")

    print(f"\nNodes included in topology: {len(nodes)}")
    print("\nExample distance matrix (first 5 sensors):")
    print(distance_df.iloc[:5, :5].round(2).to_string())
    print("\nSaved:")
    print("processed_data/topology_nodes.csv")
    print("processed_data/sensor_distances.csv")


if __name__ == "__main__":
    build_topology()
