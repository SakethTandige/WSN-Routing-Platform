
from pathlib import Path
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

DATA_FILE = Path("processed_data/topology_nodes.csv")
MAX_RANGE = 35.0


def build_connectivity():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing topology file: {DATA_FILE.resolve()}"
        )

    nodes = pd.read_csv(DATA_FILE)

    required = {"moteid", "x", "y"}
    if not required.issubset(nodes.columns):
        raise ValueError("Expected columns: moteid, x, y")

    graph = nx.Graph()

    for _, node in nodes.iterrows():
        graph.add_node(
            int(node["moteid"]),
            x=float(node["x"]),
            y=float(node["y"])
        )

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            first = nodes.iloc[i]
            second = nodes.iloc[j]

            distance = (
                (first["x"] - second["x"]) ** 2
                + (first["y"] - second["y"]) ** 2
            ) ** 0.5

            if 0 < distance <= MAX_RANGE:
                graph.add_edge(
                    int(first["moteid"]),
                    int(second["moteid"]),
                    distance=float(distance)
                )

    nodes["degree"] = nodes["moteid"].apply(
        lambda node_id: graph.degree(int(node_id))
    )

    output_dir = Path("processed_data")
    output_dir.mkdir(exist_ok=True)

    nodes.to_csv(output_dir / "topology_with_degree.csv", index=False)

    edge_data = [
        {
            "source": source,
            "target": target,
            "distance": attributes["distance"]
        }
        for source, target, attributes in graph.edges(data=True)
    ]

    pd.DataFrame(
        edge_data,
        columns=["source", "target", "distance"]
    ).to_csv(output_dir / "wireless_links.csv", index=False)

    print("\nWIRELESS CONNECTIVITY REPORT")
    print("=" * 40)
    print(f"Sensor nodes: {graph.number_of_nodes()}")
    print(f"Wireless links: {graph.number_of_edges()}")
    print(f"Maximum assumed range: {MAX_RANGE} metres")
    print(f"Connected components: {nx.number_connected_components(graph)}")
    print(f"Average node degree: {sum(dict(graph.degree()).values()) / graph.number_of_nodes():.2f}")

    print("\nNode degrees:")
    print(
        nodes[["moteid", "degree"]]
        .sort_values("moteid")
        .to_string(index=False)
    )

    plt.figure(figsize=(10, 7))

    positions = {
        int(row["moteid"]): (row["x"], row["y"])
        for _, row in nodes.iterrows()
    }

    nx.draw_networkx_edges(
        graph, positions, alpha=0.35, width=0.8
    )
    nx.draw_networkx_nodes(
        graph, positions, node_size=90
    )

    plt.title("Intel Berkeley Sensor Topology")
    plt.xlabel("X coordinate (m)")
    plt.ylabel("Y coordinate (m)")
    plt.axis("equal")
    plt.tight_layout()

    graph_file = output_dir / "wireless_topology.png"
    plt.savefig(graph_file, dpi=150)
    plt.close()

    print("\nSaved:")
    print("processed_data/topology_with_degree.csv")
    print("processed_data/wireless_links.csv")
    print(graph_file.resolve())


if __name__ == "__main__":
    build_connectivity()
                   