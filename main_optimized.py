from dataclasses import dataclass
from pathlib import Path
import math
import time
import random
import argparse
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "processed_data" / "topology_nodes.csv"
OUTPUT_DIR = PROJECT_DIR / "processed_data"

INITIAL_ENERGY = 3.0
PACKET_BITS = 2000
MAX_RANGE = 10.0
CH_COUNT = 2
MAX_ROUNDS = 5000

# Base station coordinates
BS_X = 20.0
BS_Y = 16.0
BASE_STATION_ID = 0

ALGORITHM = "proposed"  # Options: proposed, leach, pso.
RANDOM_SEED = 42
OUTPUT_DIR = PROJECT_DIR / "processed_data" / f"{ALGORITHM}_v5_experiment_{MAX_ROUNDS}"

# Radio energy model
E_ELEC = 50e-9             # J/bit
E_FS = 10e-12              # J/bit/m^2
E_MP = 0.0013e-12          # J/bit/m^4
E_DA = 5e-9                # J/bit for data aggregation

D0 = math.sqrt(E_FS / E_MP)

# Cluster-head scoring weights
ENERGY_WEIGHT = 0.5
DISTANCE_WEIGHT = 0.3
CONNECTIVITY_WEIGHT = 0.2

# Cluster-head spread: prefer heads at least this far apart.
# If there are not enough candidates, the algorithm fills remaining slots.
MIN_HEAD_SEPARATION = MAX_RANGE * 0.5

# Set True to display plots after saving them.
SHOW_PLOTS = False
RELAY_PENALTY = 0.15  # Experimental, not tuned.
ENERGY_FLOOR = 0.05 * INITIAL_ENERGY


@dataclass
class SensorNode:
    node_id: int
    x: float
    y: float
    energy: float


def distance(a, b):
    """Euclidean distance between two nodes."""
    return math.hypot(a.x - b.x, a.y - b.y)


def transmission_energy(distance_m, bits=PACKET_BITS):
    """Energy consumed by a sender under the first-order radio model."""
    if distance_m < D0:
        amplifier_energy = E_FS * distance_m**2
    else:
        amplifier_energy = E_MP * distance_m**4

    return bits * (E_ELEC + amplifier_energy)


def reception_energy(bits=PACKET_BITS):
    """Energy consumed by a sensor receiving a packet."""
    return bits * E_ELEC


def load_topology():
    """Load the actual sensor IDs and coordinates from topology_nodes.csv."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing topology file: {DATA_FILE}\n"
            "Run topology_builder.py first."
        )

    table = pd.read_csv(DATA_FILE)
    required = {"moteid", "x", "y"}

    if not required.issubset(table.columns):
        raise ValueError(
            "topology_nodes.csv must contain columns: moteid, x, y"
        )

    table = table[["moteid", "x", "y"]].dropna().copy()
    table["moteid"] = table["moteid"].astype(int)
    table["x"] = table["x"].astype(float)
    table["y"] = table["y"].astype(float)

    if table.empty:
        raise ValueError("No valid sensor coordinates were found.")

    if table["moteid"].duplicated().any():
        duplicates = table.loc[
            table["moteid"].duplicated(), "moteid"
        ].tolist()
        raise ValueError(f"Duplicate sensor IDs found: {duplicates}")

    if BASE_STATION_ID in set(table["moteid"]):
        raise ValueError(
            f"Base-station ID {BASE_STATION_ID} conflicts with a sensor ID."
        )

    nodes = [
        SensorNode(
            node_id=int(row.moteid),
            x=float(row.x),
            y=float(row.y),
            energy=INITIAL_ENERGY,
        )
        for row in table.itertuples(index=False)
    ]

    base_station = SensorNode(
        node_id=BASE_STATION_ID,
        x=BS_X,
        y=BS_Y,
        energy=float("inf"),
    )

    return nodes, base_station


def build_wireless_graph(nodes, base_station):
    """
    Build a graph containing every sensor and the base station.
    Sensor-to-sensor and sensor-to-base links are added when in range.
    """
    graph = nx.Graph()
    node_lookup = {node.node_id: node for node in nodes}
    node_lookup[base_station.node_id] = base_station

    for node in nodes:
        graph.add_node(
            node.node_id,
            sensor=node,
            x=node.x,
            y=node.y,
            is_base_station=False,
        )

    graph.add_node(
        base_station.node_id,
        sensor=base_station,
        x=base_station.x,
        y=base_station.y,
        is_base_station=True,
    )

    all_nodes = nodes + [base_station]

    for i in range(len(all_nodes)):
        first = all_nodes[i]

        for j in range(i + 1, len(all_nodes)):
            second = all_nodes[j]
            d = distance(first, second)

            if 0 < d <= MAX_RANGE:
                tx = transmission_energy(d)
                rx = (
                    0.0
                    if second.node_id == BASE_STATION_ID
                    else reception_energy()
                )

                # Small positive edge cost for Dijkstra.
                graph.add_edge(
                    first.node_id,
                    second.node_id,
                    distance=d,
                    energy_cost=tx + rx,
                    tx_energy=tx,
                )

    return graph, node_lookup


def pso_cluster_heads(alive, base_station, graph):
    """Random-key PSO: optimize head sets using estimated communication cost."""
    count = min(CH_COUNT, len(alive))
    ids = [n.node_id for n in alive]
    sensor_graph = graph.subgraph(ids)
    full_graph = graph.subgraph(ids + [base_station.node_id])
    n = len(ids)
    # Precompute shortest-path costs; the simulator retains its shared routing.
    costs = np.full((n, n), np.inf)
    for j, head in enumerate(ids):
        lengths = nx.single_source_dijkstra_path_length(sensor_graph, head, weight="energy_cost")
        costs[:, j] = [lengths.get(i, np.inf) for i in ids]
    lengths = nx.single_source_dijkstra_path_length(full_graph, base_station.node_id, weight="energy_cost")
    bs = np.array([lengths.get(i, np.inf) for i in ids])
    energy = np.array([node.energy for node in alive])
    def fitness(keys):
        chosen = np.argsort(-keys, kind="stable")[:count]
        member_cost = np.min(costs[:, chosen], axis=1)
        # Penalize unreachable readings, then energy and depleted heads.
        unreachable = np.count_nonzero(~np.isfinite(member_cost)) + np.count_nonzero(~np.isfinite(bs[chosen]))
        communication = np.sum(member_cost[np.isfinite(member_cost)]) + np.sum(bs[chosen][np.isfinite(bs[chosen])])
        depletion = np.sum(1 - energy[chosen] / INITIAL_ENERGY)
        return float(unreachable * 1000 + communication + 0.001 * depletion)
    swarm_size, iterations = 16, 20
    rng = np.random.default_rng(random.getrandbits(64))
    x = rng.random((swarm_size, n))
    v = rng.uniform(-0.1, 0.1, x.shape)
    personal = x.copy()
    values = np.array([fitness(row) for row in x])
    best = personal[np.argmin(values)].copy()
    for _ in range(iterations):
        v = 0.7 * v + 1.5 * rng.random(x.shape) * (personal - x) + 1.5 * rng.random(x.shape) * (best - x)
        x = np.clip(x + v, 0, 1)
        scores = np.array([fitness(row) for row in x])
        improved = scores < values
        personal[improved] = x[improved]
        values[improved] = scores[improved]
        best = personal[np.argmin(values)].copy()
    return [alive[i] for i in np.argsort(-best, kind="stable")[:count]]


def proposed_cluster_heads(nodes, base_station, graph):
    """Enumerate head pairs using a directed minimum-energy cost estimate."""
    from itertools import combinations
    ids = sorted(n.node_id for n in nodes if n.energy > 0)
    lookup = {n.node_id: n for n in nodes}
    lookup[BASE_STATION_ID] = base_station
    id_set = set(ids)
    penalties = {i: battery_penalty(lookup[i]) for i in ids + [BASE_STATION_ID]}
    # Reverse directed graph: each edge reserves reception at a relay.
    directed = nx.DiGraph()
    directed.add_nodes_from(ids + [BASE_STATION_ID])
    for u, v, attrs in graph.edges(data=True):
        for a, b in ((u,v),(v,u)):
            if a not in id_set or b not in directed:
                continue
            tx = attrs["tx_energy"] if "tx_energy" in attrs else transmission_energy(attrs["distance"])
            rx = 0 if b == BASE_STATION_ID else reception_energy()
            if lookup[a].energy >= tx and lookup[b].energy >= rx:
                directed.add_edge(a,b,weight=tx * penalties[a] + rx * penalties[b])
    bs = nx.single_source_dijkstra_path_length(directed.reverse(copy=False), BASE_STATION_ID)
    candidates = [i for i in ids if i in bs and lookup[i].energy >= E_DA*PACKET_BITS]
    if not candidates:
        return []
    sensor = directed.subgraph(ids).reverse(copy=False)
    costs = np.array([[d.get(i,np.inf) for i in ids] for d in
                      (nx.single_source_dijkstra_path_length(sensor,h) for h in candidates)])
    best = None
    # Batch the exact same candidate sets; keep memory bounded.
    from itertools import islice
    pairs = combinations(range(len(candidates)), min(CH_COUNT,len(candidates)))
    bs_cost = np.array([bs[h] for h in candidates])
    energies = np.array([lookup[h].energy for h in candidates])
    while True:
        batch = list(islice(pairs, 256))
        if not batch:
            break
        indices = np.asarray(batch, dtype=int)
        c = costs[indices[:, 0]].copy()
        for col in range(1, indices.shape[1]):
            np.minimum(c, costs[indices[:, col]], out=c)
        valid = np.isfinite(c)
        counts = valid.sum(axis=1)
        # Preserve original compacted sum order for disconnected cases.
        sums = np.where(valid, c, 0.0).sum(axis=1)
        for k in np.flatnonzero(counts != c.shape[1]):
            sums[k] = c[k, valid[k]].sum()
        estimates = sums + bs_cost[indices].sum(axis=1) + counts * E_DA * PACKET_BITS
        depletion = -energies[indices].sum(axis=1)
        # Candidate tuples are already lexicographically ordered.
        k = int(np.lexsort((np.arange(len(batch)), depletion, estimates, -counts))[0])
        heads = tuple(candidates[j] for j in batch[k])
        key = (-int(counts[k]), float(estimates[k]), float(depletion[k]), heads)
        if best is None or key < best[0]:
            best = (key, heads)
    return [lookup[h] for h in best[1]]


def battery_penalty(node):
    return 1.0 + (RELAY_PENALTY if ALGORITHM == "proposed" else 0.0) * max(0.0, INITIAL_ENERGY / max(node.energy, ENERGY_FLOOR) - 1.0)


def route_weight(graph, source, lookup):
    """Directed cost in joules, with a residual-energy penalty.
    Reserve reception energy at intermediate senders before forwarding.
    """
    penalties = {}
    def penalty(node):
        if node.node_id not in penalties:
            penalties[node.node_id] = battery_penalty(node)
        return penalties[node.node_id]
    def weight(u, v, attrs):
        tx = attrs["tx_energy"] if "tx_energy" in attrs else transmission_energy(attrs["distance"])
        rx = 0.0 if v == BASE_STATION_ID else reception_energy()
        a, b = lookup[u], lookup[v]
        reserve = 0.0 if u == source else reception_energy()
        if u == BASE_STATION_ID or a.energy < tx + reserve:
            return None
        if v != BASE_STATION_ID and b.energy < rx:
            return None
        return tx * penalty(a) + (rx * penalty(b) if rx else 0.0)
    return weight


def feasible_route(graph, source, target, lookup):
    try:
        return nx.dijkstra_path(graph, source, target, weight=route_weight(graph, source, lookup))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def route_costs(route, lookup):
    costs = {}
    for u, v in zip(route, route[1:]):
        costs[u] = costs.get(u, 0.0) + transmission_energy(distance(lookup[u], lookup[v]))
        if v != BASE_STATION_ID:
            costs[v] = costs.get(v, 0.0) + reception_energy()
    return costs


def pay_costs(costs, lookup):
    # Atomic accounting: no partial transmission and no discarded battery.
    if any(lookup[i].energy < cost for i, cost in costs.items()):
        return False
    for i, cost in costs.items():
        lookup[i].energy = max(0.0, lookup[i].energy - cost)
    return True


def form_clusters(nodes, heads, graph):
    clusters = {h.node_id: [] for h in heads}
    lookup = {n.node_id: n for n in nodes}
    live = graph.subgraph([n.node_id for n in nodes if n.energy > 0])
    for n in nodes:
        if n.energy <= 0 or n.node_id in clusters:
            continue
        choices = []
        for h in heads:
            path = feasible_route(live, n.node_id, h.node_id, lookup)
            if path:
                w = route_weight(live, n.node_id, lookup)
                choices.append((sum(w(u,v,live[u][v]) for u,v in zip(path,path[1:])), h.node_id))
        if choices:
            clusters[min(choices)[1]].append(n)
    return clusters


def send_member_to_head(member, head, graph, nodes, node_lookup):
    live = graph.subgraph([n.node_id for n in nodes if n.energy > 0])
    route = feasible_route(live, member.node_id, head.node_id, node_lookup)
    return bool(route) and pay_costs(route_costs(route, node_lookup), node_lookup)


def live_routing_graph(graph, nodes, base_station):
    """Return a graph containing only live sensors plus the base station."""
    live_ids = {
        node.node_id for node in nodes if node.energy > 0
    }
    live_ids.add(base_station.node_id)
    return graph.subgraph(live_ids).copy()


def deliver_to_base_station(head, base_station, graph, node_lookup, readings=1):
    route = feasible_route(graph, head.node_id, base_station.node_id, node_lookup)
    if not route:
        return False, []
    costs = route_costs(route, node_lookup)
    costs[head.node_id] = costs.get(head.node_id, 0.0) + E_DA * PACKET_BITS * readings
    return pay_costs(costs, node_lookup), route


def proposed_round(nodes, base_station, graph, node_lookup):
    # Reserve the complete aggregate delivery before committing member transfers.
    pending = {n.node_id for n in nodes if n.energy > 0}
    generated = len(pending)
    heads = select_cluster_heads(nodes, base_station, graph)
    clusters = form_clusters(nodes, heads, graph)
    delivered_ids = set()
    routes = []
    tx_j = rx_j = agg_j = 0.0
    hops = fallback = 0
    def record(path):
        nonlocal tx_j, rx_j, hops
        for u,v in zip(path,path[1:]):
            tx_j += transmission_energy(distance(node_lookup[u],node_lookup[v]))
            rx_j += 0 if v == BASE_STATION_ID else reception_energy()
            hops += 1
    def aggregate_plan(head, count):
        path = feasible_route(graph, head, BASE_STATION_ID, node_lookup)
        if not path:
            return [], {}
        costs = route_costs(path, node_lookup)
        costs[head] = costs.get(head, 0.0) + E_DA * PACKET_BITS * count
        if any(node_lookup[i].energy < c for i,c in costs.items()):
            return [], {}
        return path, costs
    head_ids = {h.node_id for h in heads}
    for head in heads:
        h = head.node_id
        path, reserve = aggregate_plan(h, 1)
        if not path:
            continue
        # Reserve energy by deducting it temporarily. It is logged only on commit.
        pay_costs(reserve, node_lookup)
        accepted = [h]
        own = [n.node_id for n in clusters[h]]
        # Second head also tries readings rejected by the first head.
        candidates = own + (sorted(pending - head_ids - set(own)) if head == heads[-1] else [])
        for m in candidates:
            if m not in pending or m in accepted:
                continue
            live = graph.subgraph([n.node_id for n in nodes if n.energy > 0])
            member_path = feasible_route(live, m, h, node_lookup)
            if not member_path:
                continue
            costs = route_costs(member_path, node_lookup)
            costs[h] = costs.get(h, 0.0) + E_DA * PACKET_BITS
            if pay_costs(costs, node_lookup):
                accepted.append(m)
                record(member_path)
        record(path)
        agg_j += E_DA * PACKET_BITS * len(accepted)
        delivered_ids.update(accepted)
        pending.difference_update(accepted)
        routes.append((h, path, True))
    failures = []
    for m in sorted(pending):
        path = feasible_route(graph, m, BASE_STATION_ID, node_lookup)
        if path and pay_costs(route_costs(path, node_lookup), node_lookup):
            record(path)
            delivered_ids.add(m)
            fallback += 1
        else:
            failures.append((m, "no_feasible_direct_or_cluster_delivery"))
    return {"generated": generated, "delivered": len(delivered_ids), "heads": [h.node_id for h in heads], "routes": routes, "tx_j": tx_j, "rx_j": rx_j, "agg_j": agg_j, "hops": hops, "fallback": fallback, "failures": failures}



def select_cluster_heads(nodes, base_station, graph):
    if ALGORITHM == "proposed":
        return proposed_cluster_heads(nodes, base_station, graph)
    alive = [n for n in nodes if n.energy > 0]
    if not alive:
        return []
    if ALGORITHM == "leach":
        return random.sample(alive, min(CH_COUNT, len(alive)))
    return pso_cluster_heads(alive, base_station, graph)


def baseline_round(nodes, base_station, graph, lookup):
    pending = {n.node_id for n in nodes if n.energy > 0}
    heads = select_cluster_heads(nodes, base_station, graph)
    clusters = form_clusters(nodes, heads, graph)
    delivered = set()
    tx = rx = agg = 0.0
    hops = 0
    routes = []
    def record(path):
        nonlocal tx, rx, hops
        for u, v in zip(path, path[1:]):
            tx += transmission_energy(distance(lookup[u], lookup[v]))
            rx += 0 if v == BASE_STATION_ID else reception_energy()
            hops += 1
    for head in heads:
        h = head.node_id
        accepted = [h]
        for member in clusters[h]:
            live = graph.subgraph([n.node_id for n in nodes if n.energy > 0])
            path = feasible_route(live, member.node_id, h, lookup)
            if path and pay_costs(route_costs(path, lookup), lookup):
                record(path)
                accepted.append(member.node_id)
        cost = E_DA * PACKET_BITS * len(accepted)
        if not pay_costs({h: cost}, lookup):
            continue
        agg += cost
        path = feasible_route(graph, h, BASE_STATION_ID, lookup)
        success = bool(path) and pay_costs(route_costs(path, lookup), lookup)
        routes.append((h, path, success))
        if success:
            record(path)
            delivered.update(accepted)
    return dict(generated=len(pending), delivered=len(delivered), heads=[h.node_id for h in heads], routes=routes, tx_j=tx, rx_j=rx, agg_j=agg, hops=hops, fallback=0, failures=[(i,"not_delivered_by_baseline") for i in sorted(pending-delivered)])


def run_round(nodes, base_station, graph, lookup):
    before = sum(n.energy for n in nodes)
    result = (proposed_round if ALGORITHM == "proposed" else baseline_round)(nodes, base_station, graph, lookup)
    spent = before - sum(n.energy for n in nodes)
    logged = result["tx_j"] + result["rx_j"] + result["agg_j"]
    if not math.isclose(spent, logged, abs_tol=1e-9):
        raise RuntimeError(f"Energy accounting mismatch: {spent} vs {logged}")
    assert 0 <= result["delivered"] <= result["generated"] <= len(nodes)
    return result

def save_topology_plot(graph, node_lookup, output_path):
    """Save the complete sensor topology and mark the base station."""
    positions = {
        node_id: (node.x, node.y)
        for node_id, node in node_lookup.items()
    }

    sensor_ids = [
        node_id
        for node_id in graph.nodes
        if node_id != BASE_STATION_ID
    ]

    plt.figure(figsize=(10, 7))
    nx.draw_networkx_edges(graph, positions, alpha=0.25, width=0.7)
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=sensor_ids,
        node_size=65,
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=[BASE_STATION_ID],
        node_size=180,
        node_shape="s",
    )
    nx.draw_networkx_labels(graph, positions, font_size=6)
    plt.title(f"Intel Berkeley Topology (range = {MAX_RANGE:g})")
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def save_results(rounds, energy_history, alive_history, pdr_history):
    """Save the three principal simulation-result graphs."""
    plots = [
        (
            rounds,
            energy_history,
            "Total residual sensor energy (J)",
            "WSN Residual Energy Over Time",
            "residual_energy.png",
        ),
        (
            rounds,
            alive_history,
            "Alive sensor nodes",
            "WSN Network Lifetime",
            "network_lifetime.png",
        ),
        (
            rounds,
            pdr_history,
            "Cumulative packet delivery ratio",
            "Packet Delivery Ratio Over Time",
            "packet_delivery_ratio.png",
        ),
    ]

    for x_values, y_values, y_label, title, filename in plots:
        plt.figure(figsize=(10, 5))
        plt.plot(x_values, y_values)
        plt.xlabel("Communication round")
        plt.ylabel(y_label)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=160)

        if SHOW_PLOTS:
            plt.show()

        plt.close()


def main():
    random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    nodes, base_station = load_topology()
    graph, node_lookup = build_wireless_graph(nodes, base_station)

    # Save a topology link list for inspection and later experiments.
    topology_rows = [
        {
            "moteid": node.node_id,
            "x": node.x,
            "y": node.y,
            "initial_energy_j": INITIAL_ENERGY,
        }
        for node in nodes
    ]
    pd.DataFrame(topology_rows).to_csv(
        OUTPUT_DIR / "simulation_nodes.csv",
        index=False,
    )

    link_rows = [
        {
            "source": source,
            "target": target,
            "distance": attributes["distance"],
            "energy_cost_j": attributes["energy_cost"],
        }
        for source, target, attributes in graph.edges(data=True)
    ]
    pd.DataFrame(link_rows).to_csv(
        OUTPUT_DIR / "simulation_links.csv",
        index=False,
    )

    print("\nWSN ROUTING SIMULATION")
    print("=" * 55)
    print(f"Algorithm: {ALGORITHM}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Sensor nodes: {len(nodes)}")
    print(f"Wireless links including base-station links: {graph.number_of_edges()}")
    print(f"Assumed radio range: {MAX_RANGE:g}")
    print(f"Initial energy per sensor: {INITIAL_ENERGY:.3f} J")
    print(f"Total initial sensor energy: {sum(n.energy for n in nodes):.3f} J")
    print(f"Packet size: {PACKET_BITS} bits")
    print(f"Target cluster heads: {CH_COUNT}")
    print(f"Base station: ({BS_X:g}, {BS_Y:g}), unlimited energy")
    print(f"Radio threshold d0: {D0:.2f} coordinate units")
    print(f"Connected components (including base station): "
          f"{nx.number_connected_components(graph)}")

    save_topology_plot(
        graph,
        node_lookup,
        OUTPUT_DIR / "simulation_topology.png",
    )

    initial_node_count = len(nodes)
    initial_total_energy = sum(node.energy for node in nodes)

    first_death = None
    half_nodes_dead = None
    last_death = None

    rounds = []
    energy_history = []
    alive_history = []
    pdr_history = []
    generated_total = 0
    delivered_total = 0
    round_times = []
    node_rows = []
    head_rows = []
    round_rows = []
    connected_rows = []
    diagnostic_rows = []
    failure_rows = []
    fallback_rows = []
    for node in nodes:
        node_rows.append((0, node.node_id, node.energy, node.energy > 0))

    for round_no in range(1, MAX_ROUNDS + 1):
        alive_before = sum(node.energy > 0 for node in nodes)


        start_time = time.perf_counter()
        result = run_round(nodes, base_station, graph, node_lookup)
        round_times.append(time.perf_counter() - start_time)

        diagnostic_rows.append((round_no, result["tx_j"], result["rx_j"], result["agg_j"], result["hops"]))
        failure_rows.extend((round_no, m, reason) for m, reason in result["failures"])
        fallback_rows.append((round_no, result["fallback"]))
        generated_total += result["generated"]
        delivered_total += result["delivered"]

        alive_after = sum(node.energy > 0 for node in nodes)
        total_residual = sum(node.energy for node in nodes)
        connected = len(nx.node_connected_component(live_routing_graph(graph, nodes, base_station), BASE_STATION_ID)) - 1
        feasible = sum(bool(feasible_route(graph, n.node_id, BASE_STATION_ID, node_lookup)) for n in nodes if n.energy > 0)
        connected_rows.append((round_no, alive_after, connected, feasible))
        for node in nodes:
            node_rows.append((round_no, node.node_id, node.energy, node.energy > 0))
        for head_id in result["heads"]:
            head_rows.append((round_no, head_id))
        round_rows.append((round_no, round_times[-1], result["generated"], result["delivered"]))

        if first_death is None and alive_after < initial_node_count:
            first_death = round_no

        if (
            half_nodes_dead is None
            and alive_after <= initial_node_count / 2
        ):
            half_nodes_dead = round_no

        if alive_after == 0 and last_death is None:
            last_death = round_no

        rounds.append(round_no)
        energy_history.append(total_residual)
        alive_history.append(alive_after)
        pdr_history.append(
            delivered_total / generated_total
            if generated_total
            else 0.0
        )

        if round_no == 1 or round_no % 100 == 0:
            round_pdr = (
                result["delivered"] / result["generated"]
                if result["generated"]
                else 0.0
            )
            print(
                f"Round {round_no:4d}: "
                f"alive={alive_after:2d}/{initial_node_count}, "
                f"delivered readings={result['delivered']}/"
                f"{result['generated']}, "
                f"round PDR={round_pdr:.3f}, "
                f"residual energy={total_residual:.6f} J"
            )


    if not rounds:
        print("No rounds were simulated because no sensors were alive.")
        return

    total_pdr = (
        delivered_total / generated_total
        if generated_total
        else 0.0
    )
    average_round_time = (
        sum(round_times) / len(round_times)
        if round_times
        else 0.0
    )

    print("\nSIMULATION SUMMARY")
    print("=" * 55)
    print(f"Algorithm: {ALGORITHM}")
    print(f"Initial sensor count: {initial_node_count}")
    print(f"Initial total sensor energy: {initial_total_energy:.6f} J")
    print(f"FND (first node death): {first_death}")
    print(f"HND (half the nodes dead): {half_nodes_dead}")
    print(f"LND (last node death): {last_death}")
    print(f"Rounds simulated: {len(rounds)}")
    print(f"Final alive sensors: {alive_history[-1]}")
    print(f"Final topologically connected sensors: {connected_rows[-1][2]}")
    print(f"Final sensors with feasible single-packet BS path: {connected_rows[-1][3]}")
    print(f"Energy per delivered reading (uJ): {(initial_total_energy-energy_history[-1])*1e6/delivered_total:.3f}" if delivered_total else "Energy per delivered reading: undefined")
    print(f"Final residual sensor energy: {energy_history[-1]:.6f} J")
    print(f"Generated sensor readings: {generated_total}")
    print(f"Delivered sensor readings: {delivered_total}")
    print(f"Undelivered sensor readings: {generated_total - delivered_total}")
    print(f"Cumulative reading delivery ratio: {total_pdr:.4f}")
    print(f"Average simulation time per round: {average_round_time:.6f} s")

    if last_death is None:
        print("Network did not fully die within the configured round limit.")

    save_results(rounds, energy_history, alive_history, pdr_history)

    summary = pd.DataFrame(
        {
            "round": rounds,
            "alive_nodes": alive_history,
            "residual_energy_j": energy_history,
            "cumulative_delivery_ratio": pdr_history,
        }
    )
    summary.to_csv(OUTPUT_DIR / "simulation_results.csv", index=False)
    pd.DataFrame(connected_rows, columns=["round", "alive_nodes", "connected_nodes", "feasible_bs_nodes"]).to_csv(OUTPUT_DIR / "connectivity_history.csv", index=False)

    pd.DataFrame(node_rows, columns=["round", "moteid", "residual_energy_j", "alive"]).to_csv(OUTPUT_DIR / "node_energy_history.csv", index=False)
    pd.DataFrame(head_rows, columns=["round", "moteid"]).to_csv(OUTPUT_DIR / "cluster_head_history.csv", index=False)
    counts = pd.Series([row[1] for row in head_rows], dtype=int).value_counts()
    pd.DataFrame({"moteid": [n.node_id for n in nodes], "selection_count": [int(counts.get(n.node_id, 0)) for n in nodes], "final_residual_energy_j": [n.energy for n in nodes]}).to_csv(OUTPUT_DIR / "node_summary.csv", index=False)
    pd.DataFrame(round_rows, columns=["round", "execution_time_s", "generated_readings", "delivered_readings"]).to_csv(OUTPUT_DIR / "round_details.csv", index=False)
    pd.DataFrame(diagnostic_rows, columns=["round","tx_energy_j","rx_energy_j","aggregation_energy_j","hop_count"]).to_csv(OUTPUT_DIR / "energy_breakdown.csv", index=False)
    pd.DataFrame(failure_rows, columns=["round", "moteid", "reason"]).to_csv(OUTPUT_DIR / "delivery_failures.csv", index=False)
    pd.DataFrame(fallback_rows, columns=["round", "fallback_delivered"]).to_csv(OUTPUT_DIR / "fallback_history.csv", index=False)
    demand = initial_node_count * MAX_ROUNDS
    metrics = dict(algorithm=ALGORITHM, seed=RANDOM_SEED, rounds=len(rounds), initial_nodes=initial_node_count, initial_energy_j=initial_total_energy, residual_energy_j=energy_history[-1], energy_consumed_j=initial_total_energy-energy_history[-1], generated=generated_total, delivered=delivered_total, lost_generated=generated_total-delivered_total, scheduled_readings=demand, unmet_scheduled_readings=demand-delivered_total, delivery_ratio=total_pdr, scheduled_delivery_ratio=delivered_total/demand, energy_per_reading_uj=(initial_total_energy-energy_history[-1])*1e6/delivered_total if delivered_total else None, alive=alive_history[-1], feasible=connected_rows[-1][3], FND=first_death, HND=half_nodes_dead, LND=last_death, first_functional_loss=next((r[0] for r in connected_rows if r[3]<initial_node_count),None), average_round_time_s=average_round_time)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(metrics, indent=2))
    print(f"Scheduled reading delivery ratio: {delivered_total/demand:.4f}")
    print("\nSaved output files in:")
    print(OUTPUT_DIR)
    print("- simulation_topology.png")
    print("- residual_energy.png")
    print("- network_lifetime.png")
    print("- packet_delivery_ratio.png")
    print("- simulation_nodes.csv")
    print("- simulation_links.csv")
    print("- simulation_results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized WSN experiment")
    parser.add_argument("--algorithm", choices=["proposed", "leach", "pso", "all"], default="all")
    parser.add_argument("--rounds", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "processed_data" / "optimized")
    args = parser.parse_args()
    if args.rounds < 1: parser.error("rounds must be positive")
    MAX_ROUNDS, RANDOM_SEED, DATA_FILE = args.rounds, args.seed, args.data
    algorithms = ["proposed", "leach", "pso"] if args.algorithm == "all" else [args.algorithm]
    root = args.output / f"rounds_{MAX_ROUNDS}_seed_{RANDOM_SEED}"
    for ALGORITHM in algorithms:
        OUTPUT_DIR = root / ALGORITHM
        if (OUTPUT_DIR / "summary.json").exists():
            raise FileExistsError(f"Completed experiment exists: {OUTPUT_DIR}; choose a different --output")
    for ALGORITHM in algorithms:
        OUTPUT_DIR = root / ALGORITHM
        main()
    rows = [json.loads((root / a / "summary.json").read_text()) for a in ("proposed", "leach", "pso") if (root / a / "summary.json").exists()]
    pd.DataFrame(rows).to_csv(root / "comparison.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
