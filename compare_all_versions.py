from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / 'processed_data'
OUT = ROOT / 'all_versions_comparison_5000'
LIMIT = 5000
INITIAL_ENERGY = 162.0
INITIAL_NODES = 54
FOLDERS = {'DEACMR V1':'proposed_detailed_experiment','DEACMR V2':'proposed_v2_experiment','DEACMR V3':'proposed_v3_experiment','LEACH':'leach_v2_experiment','PSO':'pso_v2_experiment'}

def main():
    rows, histories = [], {}
    for name, folder in FOLDERS.items():
        path = ROOT / folder
        s = pd.read_csv(path / 'simulation_results.csv')
        d = pd.read_csv(path / 'round_details.csv')
        s = s.loc[s['round'].between(1,LIMIT)].sort_values('round')
        d = d.loc[d['round'].between(1,LIMIT)].sort_values('round')
        for table in (s,d):
            if table['round'].tolist() != list(range(1,LIMIT+1)):
                raise ValueError(f'{folder}: missing or duplicate rounds in first {LIMIT} rounds')
        generated = d.generated_readings.sum()
        delivered = d.delivered_readings.sum()
        residual = s.residual_energy_j.iloc[-1]
        consumed = INITIAL_ENERGY - residual
        def death(threshold):
            matches = s.loc[s.alive_nodes <= threshold,'round']
            return int(matches.iloc[0]) if len(matches) else None
        rows.append({'algorithm':name,'rounds':LIMIT,'alive_nodes':int(s.alive_nodes.iloc[-1]),'FND':death(INITIAL_NODES-1),'HND':death(INITIAL_NODES/2),'LND':death(0),'residual_energy_j':residual,'energy_consumed_j':consumed,'generated_readings':generated,'delivered_readings':delivered,'undelivered_readings':generated-delivered,'delivery_ratio_pct':100*delivered/generated if generated else float('nan'),'energy_per_delivered_reading_uj':1e6*consumed/delivered if delivered else float('nan'),'average_round_time_ms':1000*d.execution_time_s.mean()})
        histories[name] = s
    OUT.mkdir(parents=True,exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'comparison_summary.csv',index=False,na_rep='Not reached')
    for col,label in [('residual_energy_j','Residual energy (J)'),('alive_nodes','Alive nodes'),('cumulative_delivery_ratio','Cumulative reading delivery ratio')]:
        fig,ax=plt.subplots(figsize=(10,5))
        for name,s in histories.items(): ax.plot(s['round'],s[col],label=name)
        ax.set(xlabel='Round',ylabel=label,title=label+' over 5000 rounds'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/(col+'.png'),dpi=160); plt.close(fig)
    for col,label in [('energy_consumed_j','Energy consumed (J)'),('energy_per_delivered_reading_uj','Energy per delivered reading (µJ)'),('delivery_ratio_pct','Delivery ratio (%)'),('average_round_time_ms','Mean computation time (ms)'),('delivered_readings','Delivered readings')]:
        fig,ax=plt.subplots(figsize=(9,5)); ax.bar(result.algorithm,result[col]); ax.set(ylabel=label,title=label+' at 5000 rounds'); ax.tick_params(axis='x',rotation=15); fig.tight_layout(); fig.savefig(OUT/(col+'.png'),dpi=160); plt.close(fig)
    print(result.to_string(index=False,na_rep='Not reached',float_format=lambda x:f'{x:.4f}'))
    print('\nSaved comparison to:',OUT)

if __name__ == '__main__':
    main()
