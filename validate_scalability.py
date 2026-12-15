"""Paired topology/seed experiments using the unchanged unified routing engine."""
import argparse
from pathlib import Path
import time
import random
import numpy as np
import pandas as pd
import networkx as nx
import main_unified as u


def topology(n, seed, original):
    if n == 54:
        return original.copy()
    # Connected jittered lattice, constant nominal density (5 m spacing).
    rng = np.random.default_rng(seed)
    cols = int(np.ceil(np.sqrt(n)))
    xy = np.array([(i % cols, i // cols) for i in range(n)], dtype=float)*5
    xy += rng.uniform(-0.75, 0.75, xy.shape)
    xy -= xy.mean(axis=0)
    xy += [u.BS_X, u.BS_Y]
    return pd.DataFrame(dict(moteid=np.arange(1,n+1), x=xy[:,0], y=xy[:,1]))


def run(table, algorithm, seed, rounds):
    u.ALGORITHM = algorithm
    random.seed(seed)
    np.random.seed(seed)
    nodes = [u.SensorNode(int(r.moteid),float(r.x),float(r.y),u.INITIAL_ENERGY) for r in table.itertuples()]
    bs = u.SensorNode(u.BASE_STATION_ID,u.BS_X,u.BS_Y,float('inf'))
    graph, lookup = u.build_wireless_graph(nodes,bs)
    if not nx.is_connected(graph):
        raise ValueError('Initial topology disconnected')
    n = len(nodes)
    generated = delivered = 0
    elapsed = 0.
    first_loss = None
    for r in range(1,rounds+1):
        t = time.perf_counter()
        result = u.run_round(nodes,bs,graph,lookup)
        elapsed += time.perf_counter()-t
        generated += result['generated']; delivered += result['delivered']
        feasible = sum(bool(u.feasible_route(graph,node.node_id,u.BASE_STATION_ID,lookup)) for node in nodes if node.energy>0)
        if feasible<n and first_loss is None: first_loss=r
        if r==1 or r%100==0 or r==rounds:
            print(f'  round {r}/{rounds}, delivered {delivered}, feasible {feasible}/{n}',flush=True)
    spent = n*u.INITIAL_ENERGY-sum(node.energy for node in nodes)
    return dict(nodes=n,seed=seed,algorithm=algorithm,rounds=rounds,heads=u.CH_COUNT,energy_consumed_j=spent,energy_per_reading_uj=spent*1e6/delivered if delivered else np.nan,generated=generated,delivered=delivered,delivery_ratio=delivered/generated if generated else np.nan,scheduled_delivery_ratio=delivered/(n*rounds),feasible_fraction=feasible/n,first_functional_loss=first_loss,loss_observed=int(first_loss is not None),average_round_time_s=elapsed/rounds)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--rounds',type=int,default=1000); p.add_argument('--sizes',nargs='+',type=int,default=[54,100,200,500]); p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46]); a=p.parse_args()
    if a.rounds<1 or any(n<2 for n in a.sizes): p.error('Positive rounds and at least two nodes required')
    original=pd.read_csv(u.DATA_FILE)[['moteid','x','y']].dropna()
    if len(original)!=54: raise ValueError('Expected original 54-node topology')
    root=Path(__file__).resolve().parent/'processed_data'/'validation'/f'rounds_{a.rounds}_fixed2'
    root.mkdir(parents=True,exist_ok=True)
    path=root/'runs.csv'; rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={(r['nodes'],r['seed'],r['algorithm']) for r in rows}
    for n in a.sizes:
        for seed in a.seeds:
            table=topology(n,seed,original); table.to_csv(root/f'topology_{n}_{seed}.csv',index=False)
            for alg in ['proposed','leach','pso']:
                if (n,seed,alg) in done: continue
                print(f'{n} nodes | seed {seed} | {alg}',flush=True)
                rows.append(run(table,alg,seed,a.rounds)); done.add((n,seed,alg))
                df=pd.DataFrame(rows); tmp=root/'runs.tmp'; df.to_csv(tmp,index=False); tmp.replace(path)
                metrics=['energy_consumed_j','energy_per_reading_uj','delivery_ratio','scheduled_delivery_ratio','feasible_fraction','average_round_time_s','loss_observed']
                df.groupby(['nodes','algorithm'])[metrics].agg(['count','mean','std']).to_csv(root/'statistics.csv')
    print(f'Results: {root}')

if __name__=='__main__': main()
