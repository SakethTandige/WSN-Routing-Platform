
from pathlib import Path
import pandas as pd

DATA_FILE = Path("processed_data/intel_berkeley_cleaned.csv")


def analyze_sensors():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_FILE.resolve()}"
        )

    df = pd.read_csv(DATA_FILE)

    print("\nSENSOR ANALYSIS")
    print("=" * 45)

    sensor_summary = df.groupby("moteid").agg(
        readings=("moteid", "size"),
        avg_temperature=("temperature", "mean"),
        avg_humidity=("humidity", "mean"),
        avg_light=("light", "mean"),
        avg_voltage=("voltage", "mean"),
    ).round(3)

    print("\nReadings per sensor:")
    print(sensor_summary.to_string())

    print("\nSensor IDs:")
    print(sensor_summary.index.tolist())

    output_dir = Path("processed_data")
    output_dir.mkdir(exist_ok=True)

    sensor_summary.to_csv(output_dir / "sensor_summary.csv")

    print("\nSaved: processed_data/sensor_summary.csv")


if __name__ == "__main__":
    analyze_sensors()
