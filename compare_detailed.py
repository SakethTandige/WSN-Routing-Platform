"""Compare detailed WSN logs without rerunning simulations."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / 'processed_data'
OUT = ROOT / 'detailed_comparative_results'
algorithms = {'DEACMR':'proposed','LEACH-style':'leach','PSO':'pso'}
logs, summaries, rows, deaths = {}, {}, [], []
for name, key in algorithms.items():
    folder = ROOT / f'{key}_detailed_experiment'
    h = pd.read_csv(folder / 'node_energy_history.csv')
    s = pd.read_csv(folder / 'node_summary.csv').set_index('moteid').sort_index()
    ch = pd.read_csv(folder / 'cluster_head_history.csv')
    p = h.pivot(index='round', columns='moteid', values='residual_energy_j').sort_index()
    if p.index.tolist() != list(range(2001)) or p.shape[1] != 54 or p.isna().any().any():
        raise ValueError(f'{name}: expected complete 54-node history for rounds 0–2000')
    if not p.columns.equals(s.index) or not np.allclose(p.iloc[-1], s.final_residual_energy_j):
        raise ValueError(f'{name}: node summary does not match energy history')
    if not np.array_equal(ch.groupby('moteid').size().reindex(s.index,fill_value=0), s.selection_count):
        raise ValueError(f'{name}: CH counts do not match history')
    if logs and (not p.columns.equals(next(iter(logs.values())).columns) or not np.allclose(p.iloc[0],next(iter(logs.values())).iloc[0])):
        raise ValueError('Initial node configurations differ')
    logs[name], summaries[name] = p, s
    for node in p.columns:
        dead = p.index[p[node] <= 0]
        if len(dead): deaths.append({'algorithm':name,'moteid':node,'death_round':int(dead[0]),'CH_selections':int(s.loc[node,'selection_count'])})
    final = p.iloc[-1]
    rows.append({'algorithm':name,'total_residual_j':final.sum(),'minimum_residual_j':final.min(),'mean_residual_j':final.mean(),'std_residual_j':final.std(ddof=0),'dead_nodes':int((final<=0).sum())})
OUT.mkdir(parents=True,exist_ok=True)
def save(fig, ax, filename):
    ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(OUT/filename,dpi=300); plt.close(fig)
for field, ylabel, filename in [('final_residual_energy_j','Final residual energy (J)','06_individual_node_energy.png'),('selection_count','CH selections (rounds)','07_cluster_head_frequency.png')]:
    fig,ax=plt.subplots(figsize=(15,5)); x=np.arange(54)
    for i,(name,s) in enumerate(summaries.items()): ax.bar(x+(i-1)*.26,s[field],width=.26,label=name)
    ax.set_xticks(x, next(iter(summaries.values())).index,rotation=90); ax.set(xlabel='Sensor ID',ylabel=ylabel); ax.legend(); save(fig,ax,filename)
fig,ax=plt.subplots(figsize=(8,5)); ax.boxplot([p.iloc[-1].values for p in logs.values()]); ax.set_xticks(range(1,4),list(logs)); ax.set(ylabel='Final residual energy (J)',title='Final energy distribution (all nodes)'); save(fig,ax,'08_energy_distribution.png')
fig,ax=plt.subplots(figsize=(9,5))
for name,p in logs.items(): ax.plot(p.index,p.where(p>0).min(axis=1),label=name)
ax.set(xlabel='Round',ylabel='Minimum surviving node energy (J)'); ax.legend(); save(fig,ax,'09_minimum_surviving_energy.png')
pd.DataFrame(rows).to_csv(OUT/'energy_distribution_summary.csv',index=False)
pd.DataFrame(deaths,columns=['algorithm','moteid','death_round','CH_selections']).to_csv(OUT/'node_deaths.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False)); print('Node deaths:',deaths); print('Saved to',OUT)
