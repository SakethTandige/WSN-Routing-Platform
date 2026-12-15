"""Generate comparison plots for the existing 2,000-round WSN experiments."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'processed_data'
OUT = DATA / 'comparative_results'
OUT.mkdir(parents=True, exist_ok=True)
ALGORITHMS = {'DEACMR': 'proposed', 'LEACH-style': 'leach', 'PSO': 'pso'}
# Measured averages supplied in the terminal summaries for these specific runs.
TIMES = {'DEACMR': 0.061793, 'LEACH-style': 0.052266, 'PSO': 0.086733}
COLORS = ['#2563eb', '#e59635', '#169c79']
results, initial = {}, {}
for name, folder in ALGORITHMS.items():
    path = DATA / f'{folder}_experiment'
    df = pd.read_csv(path / 'simulation_results.csv')
    nodes = pd.read_csv(path / 'simulation_nodes.csv')
    if df['round'].tolist() != list(range(1, 2001)):
        raise ValueError(f'{name}: expected rounds 1 through 2000')
    results[name] = df
    initial[name] = nodes['initial_energy_j'].sum()

def save(fig, ax, filename):
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

for field, ylabel, title, filename in [
    ('residual_energy_j', 'Residual energy (J)', 'Network residual energy', '01_residual_energy.png'),
    ('consumed', 'Energy consumed (J)', 'Cumulative energy consumption', '02_energy_consumption.png'),
    ('alive_nodes', 'Alive sensor nodes', 'Sensor node survival', '03_alive_nodes.png'),
    ('cumulative_delivery_ratio', 'Cumulative reading delivery (%)', 'Reading delivery ratio', '04_delivery_ratio.png'),
]:
    fig, ax = plt.subplots(figsize=(9, 5))
    for (name, df), color, style in zip(results.items(), COLORS, ['-', '--', '-.']):
        y = initial[name] - df['residual_energy_j'] if field == 'consumed' else df[field]
        if field == 'cumulative_delivery_ratio': y = y * 100
        ax.plot(df['round'], y, label=name, color=color, linestyle=style, linewidth=1.8)
    ax.set(xlabel='Simulation round', ylabel=ylabel, title=title)
    if field == 'alive_nodes': ax.set_ylim(0, max(df['alive_nodes'].max() for df in results.values()) + 2)
    if field == 'cumulative_delivery_ratio': ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.legend()
    save(fig, ax, filename)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(list(TIMES), [v*1000 for v in TIMES.values()], color=COLORS)
ax.bar_label(bars, fmt='%.3f', padding=3)
ax.set(ylabel='Mean time per round (ms)', title='Simulation execution time (reported runs)', ylim=(0, max(TIMES.values())*1200))
save(fig, ax, '05_execution_time.png')
rows = []
for name, df in results.items():
    last = df.iloc[-1]
    deaths = df.loc[df['alive_nodes'] < df['alive_nodes'].max(), 'round']
    rows.append({'algorithm': name, 'rounds': int(last['round']), 'initial_energy_j': initial[name], 'residual_energy_j': last['residual_energy_j'], 'energy_consumed_j': initial[name]-last['residual_energy_j'], 'alive_nodes': int(last['alive_nodes']), 'first_node_death': int(deaths.iloc[0]) if len(deaths) else 'Not reached', 'delivery_ratio': last['cumulative_delivery_ratio'], 'reported_mean_round_time_s': TIMES[name]})
pd.DataFrame(rows).to_csv(OUT / 'comparison_summary.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(f'Graphs and summary saved to {OUT}')
