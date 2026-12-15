
from pathlib import Path
import math
import pandas as pd
import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "processed_data" / "topology_nodes.csv"
OUTPUT_FILE = PROJECT_DIR / "processed_data" / "topology_scenarios.csv"

RADIO_RANGES = [10, 15, 20, 25, 35]

BASE_STATIONS = {
    "current": (50.0, 50.0),
    "central": (20.0, 16.0)
}

df = pd.read_csv(DATA_FILE)

results = []

for bs_name, (bs_x, bs_y) in BASE_STATIONS.items():
    for radio_range in RADIO_RANGES:

        graph = nx.Graph()

        # Add sensor nodes
        for _, row in df.iterrows():
            node_id = int(row["moteid"])
            graph.add_node(
                node_id,
                x=float(row["x"]),
                y=float(row["y"])
            )

        # Add the base station
        graph.add_node(0, x=bs_x, y=bs_y)

        # Create wireless links based on distance
        nodes = list(graph.nodes(data=True))

        for i in range(len(nodes)):
            id1, pos1 = nodes[i]

            for j in range(i + 1, len(nodes)):
                id2, pos2 = nodes[j]

                distance = math.hypot(
                    pos1["x"] - pos2["x"],
                    pos1["y"] - pos2["y"]
                )

                if distance <= radio_range:
                    graph.add_edge(id1, id2, weight=distance)

        # Count links separately
        sensor_links = sum(
            1 for u, v in graph.edges()
            if u != 0 and v != 0
        )

        bs_links = sum(
            1 for u, v in graph.edges()
            if u == 0 or v == 0
        )

        components = list(nx.connected_components(graph))
        bs_component = nx.node_connected_component(graph, 0)

        reachable_sensors = len(bs_component) - 1

        results.append({
            "base_station": bs_name,
            "bs_x": bs_x,
            "bs_y": bs_y,
            "radio_range": radio_range,
            "sensor_count": len(df),
            "sensor_links": sensor_links,
            "base_station_links": bs_links,
            "total_links": graph.number_of_edges(),
            "connected_components": len(components),
            "reachable_sensors": reachable_sensors,
            "unreachable_sensors": len(df) - reachable_sensors
        })

result_df = pd.DataFrame(results)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT_FILE, index=False)

print("\nTOPOLOGY SCENARIO ANALYSIS")
print("=" * 90)

print(result_df.to_string(index=False))

print("\nSaved results to:")
print(OUTPUT_FILE)
