"""
Monte Carlo Simulation - Robustheitstest
Nimmt die echten Trade-Ergebnisse, mischt sie zufaellig 1000x,
berechnet Konfidenzintervalle fuer CAGR, MaxDD, Endkapital etc.
"""
import pandas as pd
import numpy as np
from datetime import datetime

RESULTS_DIR = 'results/ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle'
INITIAL_CAPITAL = 10000
N_SIMS = 1000
YEARS = 16  # 2010-2025

np.random.seed(42)

print('Lade Trades...')
df = pd.read_csv(f'{RESULTS_DIR}/alle_trades.csv', sep=';')
pnl_pcts = df['pnl_percent'].values / 100.0  # als Dezimal (0.053 statt 5.3%)
n_trades = len(pnl_pcts)

print(f'{n_trades} Trades geladen')
print(f'Starte {N_SIMS} Simulationen...\n')

t0 = datetime.now()

# Arrays fuer Ergebnisse
sim_final_caps = np.zeros(N_SIMS)
sim_cagrs = np.zeros(N_SIMS)
sim_max_dds = np.zeros(N_SIMS)
sim_max_dd_trades = np.zeros(N_SIMS, dtype=int)  # Wie viele Trades bis Max DD
sim_pfs = np.zeros(N_SIMS)
sim_worst_streaks = np.zeros(N_SIMS, dtype=int)

for sim in range(N_SIMS):
    # Shuffle trades
    shuffled = np.random.permutation(pnl_pcts)

    # Equity curve berechnen
    equity = INITIAL_CAPITAL
    peak = equity
    max_dd = 0.0
    max_dd_trade = 0

    gross_win = 0.0
    gross_loss = 0.0
    worst_streak = 0
    cur_streak = 0

    for i, pnl in enumerate(shuffled):
        equity *= (1.0 + pnl)

        if equity > peak:
            peak = equity
        dd = (equity - peak) / peak
        if dd < max_dd:
            max_dd = dd
            max_dd_trade = i + 1

        if pnl > 0:
            gross_win += pnl
            if cur_streak > worst_streak:
                worst_streak = cur_streak
            cur_streak = 0
        else:
            gross_loss += abs(pnl)
            cur_streak += 1

    if cur_streak > worst_streak:
        worst_streak = cur_streak

    sim_final_caps[sim] = equity
    sim_cagrs[sim] = (equity / INITIAL_CAPITAL) ** (1 / YEARS) * 100 - 100
    sim_max_dds[sim] = max_dd * 100
    sim_max_dd_trades[sim] = max_dd_trade
    sim_pfs[sim] = gross_win / gross_loss if gross_loss > 0 else 99.99
    sim_worst_streaks[sim] = worst_streak

    if (sim + 1) % 200 == 0:
        print(f'  {sim+1}/{N_SIMS} Simulationen abgeschlossen...')

elapsed = (datetime.now() - t0).total_seconds()

# === ERGEBNISSE ===
print(f'\n{"="*100}')
print(f'  MONTE CARLO SIMULATION - {N_SIMS} Durchlaeufe')
print(f'  {n_trades} Trades zufaellig gemischt, {YEARS} Jahre, Start ${INITIAL_CAPITAL:,}')
print(f'{"="*100}')

# Echte Ergebnisse zum Vergleich
real_equity = INITIAL_CAPITAL
real_peak = real_equity
real_max_dd = 0.0
for pnl in pnl_pcts:
    real_equity *= (1.0 + pnl)
    if real_equity > real_peak:
        real_peak = real_equity
    dd = (real_equity - real_peak) / real_peak
    if dd < real_max_dd:
        real_max_dd = dd
real_cagr = (real_equity / INITIAL_CAPITAL) ** (1 / YEARS) * 100 - 100

print(f'\n  1. ECHTE vs SIMULIERTE ERGEBNISSE')
print(f'  {"="*70}')
print(f'  {"Metrik":<25s} {"Echt":>12s} {"MC Median":>12s} {"MC Mean":>12s}')
print(f'  {"-"*25} {"-"*12} {"-"*12} {"-"*12}')
print(f'  {"CAGR":.<25s} {real_cagr:>+11.1f}% {np.median(sim_cagrs):>+11.1f}% {np.mean(sim_cagrs):>+11.1f}%')
print(f'  {"Max Drawdown":.<25s} {real_max_dd*100:>+11.1f}% {np.median(sim_max_dds):>+11.1f}% {np.mean(sim_max_dds):>+11.1f}%')
print(f'  {"Endkapital":.<25s} ${real_equity:>11,.0f} ${np.median(sim_final_caps):>11,.0f} ${np.mean(sim_final_caps):>11,.0f}')
print(f'  {"Profit Factor":.<25s} {"":>12s} {np.median(sim_pfs):>11.2f} {np.mean(sim_pfs):>11.2f}')

# Percentile
print(f'\n  2. KONFIDENZINTERVALLE - CAGR')
print(f'  {"="*70}')
for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    val = np.percentile(sim_cagrs, p)
    bar = '#' * max(0, int(val / 2))
    print(f'  {p:>3d}. Perzentil:  {val:>+7.1f}%  {bar}')

print(f'\n  3. KONFIDENZINTERVALLE - MAX DRAWDOWN')
print(f'  {"="*70}')
for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    val = np.percentile(sim_max_dds, p)
    bar = '#' * max(0, int(abs(val) / 2))
    print(f'  {p:>3d}. Perzentil:  {val:>+7.1f}%  {bar}')

print(f'\n  4. KONFIDENZINTERVALLE - ENDKAPITAL')
print(f'  {"="*70}')
for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    val = np.percentile(sim_final_caps, p)
    print(f'  {p:>3d}. Perzentil:  ${val:>15,.0f}')

print(f'\n  5. WORST-CASE ANALYSE')
print(f'  {"="*70}')
print(f'  Schlechtester CAGR:          {np.min(sim_cagrs):>+7.1f}%')
print(f'  Bester CAGR:                 {np.max(sim_cagrs):>+7.1f}%')
print(f'  Tiefster Max DD:             {np.min(sim_max_dds):>+7.1f}%')
print(f'  Mildester Max DD:            {np.max(sim_max_dds):>+7.1f}%')
print(f'  Schlechtestes Endkapital:    ${np.min(sim_final_caps):>15,.0f}')
print(f'  Bestes Endkapital:           ${np.max(sim_final_caps):>15,.0f}')

# Ruin-Risiko
ruin_50 = (sim_max_dds < -50).sum() / N_SIMS * 100
ruin_60 = (sim_max_dds < -60).sum() / N_SIMS * 100
ruin_70 = (sim_max_dds < -70).sum() / N_SIMS * 100
ruin_80 = (sim_max_dds < -80).sum() / N_SIMS * 100
loss_total = (sim_final_caps < INITIAL_CAPITAL).sum() / N_SIMS * 100

print(f'\n  6. RUIN-RISIKO')
print(f'  {"="*70}')
print(f'  P(DD > 50%):                 {ruin_50:>6.1f}%')
print(f'  P(DD > 60%):                 {ruin_60:>6.1f}%')
print(f'  P(DD > 70%):                 {ruin_70:>6.1f}%')
print(f'  P(DD > 80%):                 {ruin_80:>6.1f}%')
print(f'  P(Verlust gesamt):           {loss_total:>6.1f}%')

# Verlust-Serien
print(f'\n  7. VERLUST-SERIEN (Monte Carlo)')
print(f'  {"="*70}')
print(f'  Avg laengste Serie:          {np.mean(sim_worst_streaks):>6.1f} Trades')
print(f'  Median laengste Serie:       {np.median(sim_worst_streaks):>6.0f} Trades')
for p in [50, 75, 90, 95, 99]:
    val = np.percentile(sim_worst_streaks, p)
    print(f'  {p:>3d}. Perzentil:              {val:>6.0f} Trades')

# Wie wahrscheinlich ist der echte CAGR?
pct_below_real = (sim_cagrs < real_cagr).sum() / N_SIMS * 100
print(f'\n  8. EINORDNUNG DER ECHTEN ERGEBNISSE')
print(f'  {"="*70}')
print(f'  Echter CAGR ({real_cagr:>+.1f}%) ist besser als {pct_below_real:.1f}% der Simulationen')
pct_dd_worse = (sim_max_dds < real_max_dd*100).sum() / N_SIMS * 100
print(f'  Echter MaxDD ({real_max_dd*100:>+.1f}%) ist besser als {100-pct_dd_worse:.1f}% der Simulationen')

print(f'\n  Gesamtzeit: {elapsed:.1f}s')
print(f'{"="*100}')
