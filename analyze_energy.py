from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent/'processed_data'
OUT=ROOT/'energy_diagnostics_5000'
LIMIT=5000
sources={'DEACMR V3':'proposed_v3_experiment','PSO':'pso_v2_experiment'}
frames=[]; summaries=[]; blocks=[]
for name,folder in sources.items():
    p=ROOT/folder
    h=pd.read_csv(p/'node_energy_history.csv')
    h=h[h['round'].between(0,LIMIT)]
    if h.duplicated(['round','moteid']).any(): raise ValueError(f'{name}: duplicate node records')
    start=h[h['round']==0].set_index('moteid')['residual_energy_j']
    end=h[h['round']==LIMIT].set_index('moteid')['residual_energy_j']
    if start.empty or set(start.index)!=set(end.index): raise ValueError(f'{name}: incomplete endpoint records')
    ch=pd.read_csv(p/'cluster_head_history.csv'); ch=ch[ch['round'].between(1,LIMIT)]
    r=pd.read_csv(p/'round_details.csv'); r=r[r['round'].between(1,LIMIT)].sort_values('round')
    if r['round'].tolist()!=list(range(1,LIMIT+1)): raise ValueError(f'{name}: incomplete or duplicate rounds')
    s=pd.read_csv(p/'simulation_nodes.csv').set_index('moteid')
    t=pd.DataFrame({'initial_j':start,'residual_j':end,'energy_used_j':start-end,'ch_count':ch.groupby('moteid').size().reindex(start.index,fill_value=0),'x':s['x'],'y':s['y']})
    t['distance_to_bs']=np.hypot(t.x-20,t.y-16)
    t['algorithm']=name; frames.append(t.reset_index())
    used=t.energy_used_j.sum(); delivered=r.delivered_readings.sum()
    summaries.append({'algorithm':name,'energy_used_j':used,'delivered':delivered,'energy_per_reading_uj':used*1e6/delivered if delivered else np.nan,'dead':int((end<=0).sum()),'residual_mean_j':end.mean(),'residual_std_j':end.std(ddof=0),'top_5_energy_share_pct':100*t.energy_used_j.nlargest(5).sum()/used if used else np.nan,'ch_energy_correlation':t.ch_count.corr(t.energy_used_j)})
    totals=h.groupby('round').residual_energy_j.sum()
    for a in range(0,LIMIT,1000):
        b=a+1000; q=r[r['round'].between(a+1,b)]; e=totals.loc[a]-totals.loc[b]; d=q.delivered_readings.sum()
        blocks.append({'algorithm':name,'rounds':f'{a+1}-{b}','energy_used_j':e,'generated':q.generated_readings.sum(),'delivered':d,'energy_per_reading_uj':e*1e6/d if d else np.nan})
OUT.mkdir(parents=True,exist_ok=True)
nodes=pd.concat(frames,ignore_index=True); summary=pd.DataFrame(summaries); periods=pd.DataFrame(blocks)
nodes.to_csv(OUT/'node_energy_comparison.csv',index=False); summary.to_csv(OUT/'energy_diagnostic_summary.csv',index=False); periods.to_csv(OUT/'energy_by_1000_rounds.csv',index=False)
for col,label in [('residual_j','Residual energy (J)'),('ch_count','CH selections'),('energy_used_j','Energy consumed (J)')]:
    ax=nodes.pivot(index='moteid',columns='algorithm',values=col).plot.bar(figsize=(15,5),width=.85)
    ax.set_ylabel(label); ax.set_xlabel('Sensor ID'); plt.tight_layout(); plt.savefig(OUT/f'{col}.png',dpi=160); plt.close()
print('\nENERGY DIAGNOSTICS\n',summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\nENERGY BY 1000 ROUNDS\n',periods.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
for name in sources:
    print(f'\n{name}: top 5 energy-consuming sensors\n',nodes[nodes.algorithm==name].nlargest(5,'energy_used_j')[['moteid','energy_used_j','residual_j','ch_count','distance_to_bs']].to_string(index=False))
print('\nSaved:',OUT)
