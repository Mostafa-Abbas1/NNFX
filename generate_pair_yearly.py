"""
Generiert Jahres-Ergebnisse pro Paar aus alle_trades.csv
Erstellt pair_yearly_results.txt mit 23 Tabellen
"""
import pandas as pd
import numpy as np

RESULTS_DIR = 'results/ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle'

# Trades laden
df = pd.read_csv(f'{RESULTS_DIR}/alle_trades.csv', sep=';')
df['entry_date'] = pd.to_datetime(df['entry_date'])
df['exit_date'] = pd.to_datetime(df['exit_date'])
df['year'] = df['exit_date'].dt.year

PAIRS = sorted(df['pair'].unique())
YEARS = sorted(df['year'].unique())

lines = []
lines.append('=' * 100)
lines.append('  NNFX STRATEGIE - JAHRES-ERGEBNISSE PRO PAAR')
lines.append('  ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE | SL=0.75 ATR | TP=2.0 ATR')
lines.append('  BE@0.10/0.05 06-24UTC | Pending(7d) | 2% flat Risk | 23 Paare')
lines.append(f'  Stand: 2026-03-15')
lines.append('=' * 100)

for pair in PAIRS:
    pdf = df[df['pair'] == pair].copy()
    lines.append('')
    lines.append('')
    lines.append(f'  {"="*90}')
    lines.append(f'  {pair}')
    lines.append(f'  {"="*90}')
    lines.append('')
    lines.append(f'  {"Jahr":>6s} | {"Trades":>7s} {"Wins":>6s} {"Losses":>7s} {"WR":>7s} {"PF":>7s} | {"PnL%":>9s} {"AvgWin%":>9s} {"AvgLoss%":>9s} | {"Phase":>5s}')
    lines.append(f'  {"------":>6s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"-------":>7s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"-----":>5s}')

    total_trades = 0
    total_wins = 0
    total_losses = 0
    total_pnl = 0.0

    for year in YEARS:
        ydf = pdf[pdf['year'] == year]
        if len(ydf) == 0:
            continue

        trades = len(ydf)
        wins = len(ydf[ydf['pnl_percent'] > 0])
        losses = len(ydf[ydf['pnl_percent'] <= 0])
        wr = wins / trades * 100 if trades > 0 else 0
        pnl = ydf['pnl_percent'].sum()

        win_pnls = ydf[ydf['pnl_percent'] > 0]['pnl_percent']
        loss_pnls = ydf[ydf['pnl_percent'] <= 0]['pnl_percent']
        avg_win = win_pnls.mean() if len(win_pnls) > 0 else 0
        avg_loss = loss_pnls.mean() if len(loss_pnls) > 0 else 0

        gross_win = win_pnls.sum() if len(win_pnls) > 0 else 0
        gross_loss = abs(loss_pnls.sum()) if len(loss_pnls) > 0 else 0
        pf = gross_win / gross_loss if gross_loss > 0 else 99.99

        phase = 'IS' if year <= 2018 else 'OOS'

        total_trades += trades
        total_wins += wins
        total_losses += losses
        total_pnl += pnl

        lines.append(f'  {year:>6d} | {trades:>7d} {wins:>6d} {losses:>7d} {wr:>6.1f}% {pf:>6.2f} | {pnl:>+8.1f}% {avg_win:>+8.2f}% {avg_loss:>+8.2f}% | {"  "+phase:>5s}')

    # Total row
    total_wr = total_wins / total_trades * 100 if total_trades > 0 else 0
    all_wins = pdf[pdf['pnl_percent'] > 0]['pnl_percent']
    all_losses = pdf[pdf['pnl_percent'] <= 0]['pnl_percent']
    total_avg_win = all_wins.mean() if len(all_wins) > 0 else 0
    total_avg_loss = all_losses.mean() if len(all_losses) > 0 else 0
    total_gross_win = all_wins.sum() if len(all_wins) > 0 else 0
    total_gross_loss = abs(all_losses.sum()) if len(all_losses) > 0 else 0
    total_pf = total_gross_win / total_gross_loss if total_gross_loss > 0 else 99.99

    lines.append(f'  {"------":>6s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"-------":>7s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"-----":>5s}')
    lines.append(f'  {"TOTAL":>6s} | {total_trades:>7d} {total_wins:>6d} {total_losses:>7d} {total_wr:>6.1f}% {total_pf:>6.2f} | {total_pnl:>+8.1f}% {total_avg_win:>+8.2f}% {total_avg_loss:>+8.2f}% |')

    # IS vs OOS summary
    is_df = pdf[pdf['year'] <= 2018]
    oos_df = pdf[pdf['year'] > 2018]
    if len(is_df) > 0 and len(oos_df) > 0:
        is_pnl = is_df['pnl_percent'].sum()
        oos_pnl = oos_df['pnl_percent'].sum()
        is_wr = len(is_df[is_df['pnl_percent'] > 0]) / len(is_df) * 100
        oos_wr = len(oos_df[oos_df['pnl_percent'] > 0]) / len(oos_df) * 100
        lines.append(f'')
        lines.append(f'  IS  (2010-2018): {len(is_df):>4d} Trades, WR={is_wr:>5.1f}%, PnL={is_pnl:>+7.1f}%')
        lines.append(f'  OOS (2019-2025): {len(oos_df):>4d} Trades, WR={oos_wr:>5.1f}%, PnL={oos_pnl:>+7.1f}%')


lines.append('')
lines.append('')
lines.append('=' * 100)

output = '\n'.join(lines)
outpath = f'{RESULTS_DIR}/pair_yearly_results.txt'
with open(outpath, 'w', encoding='utf-8') as f:
    f.write(output)

print(f'Geschrieben: {outpath}')
print(f'{len(PAIRS)} Paare, {len(YEARS)} Jahre')
print(output[:3000])
print('...')
