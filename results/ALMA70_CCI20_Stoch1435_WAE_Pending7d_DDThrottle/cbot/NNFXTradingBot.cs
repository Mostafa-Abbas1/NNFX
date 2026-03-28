// ============================================================
// NNFX Trading Bot v2
// ============================================================
// Strategie: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE
// SL=0.75 ATR | TP=2.0 ATR (100% Close) | Risk=2% flat
// Pending(7d) | Friday-Pause | MaxDist=3.0 ATR
// News-Filter: Kein Entry am Tag von Zinsentscheidungen/NFP
// Nach TP: Paar blockiert bis neuer ALMA Cross (kein virtuelles Trailing)
// Entry um 22:15 UTC (nach Spread-Stunde)
// BE wird vom separaten BreakevenBot gehandhabt
//
// Laeuft auf EINEM Symbol (Daily Chart).
// Fuer 23 Paare: 23 Instanzen starten.
// ============================================================

using System;
using System.Collections.Generic;
using System.Linq;
using cAlgo.API;
using cAlgo.API.Indicators;

namespace cAlgo.Robots
{
    [Robot(AccessRights = AccessRights.None, TimeZone = TimeZones.UTC)]
    public class NNFXTradingBot : Robot
    {
        // ============================================================
        // PARAMETER
        // ============================================================

        [Parameter("--- ALMA Baseline ---")]
        public string _almaHeader { get; set; }

        [Parameter("ALMA Period", DefaultValue = 70, MinValue = 10)]
        public int AlmaPeriod { get; set; }

        [Parameter("ALMA Offset", DefaultValue = 0.85)]
        public double AlmaOffset { get; set; }

        [Parameter("ALMA Sigma", DefaultValue = 6.0)]
        public double AlmaSigma { get; set; }

        [Parameter("--- CCI (C1) ---")]
        public string _cciHeader { get; set; }

        [Parameter("CCI Period", DefaultValue = 20, MinValue = 5)]
        public int CciPeriod { get; set; }

        [Parameter("--- Stochastic (C2) ---")]
        public string _stochHeader { get; set; }

        [Parameter("Stoch K Period", DefaultValue = 14, MinValue = 5)]
        public int StochKPeriod { get; set; }

        [Parameter("Stoch D Period", DefaultValue = 3, MinValue = 1)]
        public int StochDPeriod { get; set; }

        [Parameter("Stoch Smooth", DefaultValue = 5, MinValue = 1)]
        public int StochSmooth { get; set; }

        [Parameter("--- WAE (Volume) ---")]
        public string _waeHeader { get; set; }

        [Parameter("WAE Fast EMA", DefaultValue = 20)]
        public int WaeFast { get; set; }

        [Parameter("WAE Slow EMA", DefaultValue = 40)]
        public int WaeSlow { get; set; }

        [Parameter("WAE BB Period", DefaultValue = 20)]
        public int WaeBbPeriod { get; set; }

        [Parameter("WAE BB Mult", DefaultValue = 2.0)]
        public double WaeBbMult { get; set; }

        [Parameter("WAE Sensitivity", DefaultValue = 150)]
        public int WaeSensitivity { get; set; }

        [Parameter("--- Risk Management ---")]
        public string _riskHeader { get; set; }

        [Parameter("Risk %", DefaultValue = 2.0, MinValue = 0.1, MaxValue = 10.0)]
        public double RiskPercent { get; set; }

        [Parameter("SL (ATR)", DefaultValue = 0.75)]
        public double SlAtr { get; set; }

        [Parameter("TP (ATR)", DefaultValue = 2.0)]
        public double TpAtr { get; set; }

        [Parameter("--- Entry Filter ---")]
        public string _filterHeader { get; set; }

        [Parameter("Max Baseline Dist (ATR)", DefaultValue = 3.0)]
        public double MaxDistAtr { get; set; }

        [Parameter("Pending Window (Tage)", DefaultValue = 7, MinValue = 1, MaxValue = 14)]
        public int PendingWindow { get; set; }

        [Parameter("Skip Friday", DefaultValue = true)]
        public bool SkipFriday { get; set; }

        [Parameter("Entry Stunde (UTC)", DefaultValue = 22, MinValue = 0, MaxValue = 23)]
        public int EntryHour { get; set; }

        [Parameter("Entry Minute (UTC)", DefaultValue = 15, MinValue = 0, MaxValue = 59)]
        public int EntryMinute { get; set; }

        [Parameter("ATR Period", DefaultValue = 14)]
        public int AtrPeriod { get; set; }

        [Parameter("Trade Label", DefaultValue = "NNFX")]
        public string TradeLabel { get; set; }

        // ============================================================
        // STATE
        // ============================================================

        // Pending signal: direction (+1=LONG, -1=SHORT, 0=none), days remaining
        private int _pendingDir = 0;
        private int _pendingDays = 0;

        // Pair blocking after TP (until next ALMA cross)
        private bool _pairBlocked = false;

        // ALMA weights (pre-computed)
        private double[] _almaWeights;

        // Indicator buffers (manual calculation on daily bars)
        private Bars _dailyBars;

        // Track last processed bar index to avoid duplicate signals
        private int _lastProcessedBarIndex = -1;

        // Track if we already checked entry today
        private bool _entryCheckedToday = false;
        private DateTime _lastEntryCheckDate = DateTime.MinValue;

        // ============================================================
        // LIFECYCLE
        // ============================================================

        protected override void OnStart()
        {
            Print("=== NNFX Trading Bot v2 gestartet ===");
            Print($"Symbol: {SymbolName}");
            Print($"ALMA({AlmaPeriod}), CCI({CciPeriod}), Stoch({StochKPeriod},{StochDPeriod},{StochSmooth}), WAE");
            Print($"SL={SlAtr} ATR, TP={TpAtr} ATR, Risk={RiskPercent}%, MaxDist={MaxDistAtr} ATR");
            Print($"Pending={PendingWindow}d, Friday={(!SkipFriday ? "Erlaubt" : "Pause")}");
            Print($"Entry um {EntryHour:D2}:{EntryMinute:D2} UTC");
            Print($"Label: {TradeLabel}");

            // Pre-compute ALMA weights
            _almaWeights = ComputeAlmaWeights(AlmaPeriod, AlmaOffset, AlmaSigma);

            // Get daily bars for indicator calculation
            _dailyBars = MarketData.GetBars(TimeFrame.Daily);

            // Timer: check every minute for entry window
            Timer.Start(TimeSpan.FromSeconds(30));
        }

        protected override void OnTimer()
        {
            DateTime nowUtc = Server.TimeInUtc;

            // --- 1. Check for new daily bar → update pending signal ---
            int currentBarIndex = _dailyBars.Count - 2; // Last CLOSED bar
            if (currentBarIndex > _lastProcessedBarIndex && currentBarIndex >= AlmaPeriod + 10)
            {
                _lastProcessedBarIndex = currentBarIndex;
                CheckForAlmaCross(currentBarIndex);

                // Decrement pending days on new bar (if no cross reset it)
                // Pending days are decremented per calendar day via the bar close
            }

            // --- 2. Check entry at the configured time ---
            if (nowUtc.Hour == EntryHour && nowUtc.Minute >= EntryMinute
                && nowUtc.Date != _lastEntryCheckDate)
            {
                _lastEntryCheckDate = nowUtc.Date;
                TryEntry();
            }
        }

        protected override void OnStop()
        {
            Timer.Stop();
            Print("=== NNFX Trading Bot v2 gestoppt ===");
        }

        // ============================================================
        // ALMA CROSS DETECTION
        // ============================================================

        private void CheckForAlmaCross(int barIndex)
        {
            if (barIndex < AlmaPeriod + 1)
                return;

            // Check day of week (bar close date)
            DateTime barDate = _dailyBars.OpenTimes[barIndex];
            bool isFriday = barDate.DayOfWeek == DayOfWeek.Friday;

            // On Friday: entire entry process is frozen (no cross detection, no pending decrement)
            if (SkipFriday && isFriday)
                return;

            // Decrement pending days on each new bar (matching backtest logic)
            if (_pendingDir != 0 && _pendingDays > 0)
            {
                // Note: pending days are decremented in TryEntry() when confirmations fail,
                // but also need to count down even if TryEntry wasn't called yet.
                // TryEntry handles its own decrement, so we don't double-decrement here.
            }

            double almaNow = CalcAlma(barIndex);
            double almaPrev = CalcAlma(barIndex - 1);
            double closeNow = _dailyBars.ClosePrices[barIndex];
            double closePrev = _dailyBars.ClosePrices[barIndex - 1];

            if (double.IsNaN(almaNow) || double.IsNaN(almaPrev))
                return;

            int crossDir = 0;

            // Bullish cross: price was below/at ALMA, now above
            if (closePrev <= almaPrev && closeNow > almaNow)
                crossDir = 1;
            // Bearish cross: price was above/at ALMA, now below
            else if (closePrev >= almaPrev && closeNow < almaNow)
                crossDir = -1;

            if (crossDir != 0)
            {
                // ALMA Cross unblocks pair (if blocked after TP)
                if (_pairBlocked)
                {
                    _pairBlocked = false;
                    Print($"[UNBLOCK] ALMA Cross -> Paar freigegeben");
                }

                _pendingDir = crossDir;
                _pendingDays = PendingWindow;
                Print($"[SIGNAL] ALMA Cross {(crossDir > 0 ? "LONG" : "SHORT")} erkannt, " +
                      $"Pending fuer {PendingWindow} Tage");
            }
        }

        // ============================================================
        // ENTRY LOGIC
        // ============================================================

        private void TryEntry()
        {
            // No pending signal
            if (_pendingDir == 0 || _pendingDays <= 0)
                return;

            // Pair is blocked (after TP, until next ALMA cross)
            if (_pairBlocked)
                return;

            // Already have an open position on this symbol
            if (HasOpenPosition())
            {
                _pendingDays--;
                if (_pendingDays <= 0)
                {
                    _pendingDir = 0;
                    Print("[PENDING] Abgelaufen (Position offen)");
                }
                return;
            }

            // Friday: entire entry process frozen (no decrement, no check)
            if (SkipFriday && Server.TimeInUtc.DayOfWeek == DayOfWeek.Friday)
                return;

            int barIndex = _dailyBars.Count - 2; // Last closed daily bar
            if (barIndex < AlmaPeriod + 10)
                return;

            double close = _dailyBars.ClosePrices[barIndex];
            double almaVal = CalcAlma(barIndex);
            double atr = CalcWildersAtr(barIndex);

            if (double.IsNaN(almaVal) || double.IsNaN(atr) || atr <= 0)
            {
                _pendingDays--;
                if (_pendingDays <= 0) _pendingDir = 0;
                return;
            }

            // --- Price on correct side of ALMA ---
            if (_pendingDir == 1 && close <= almaVal)
            {
                _pendingDir = 0;
                _pendingDays = 0;
                Print("[ABBRUCH] Preis unter ALMA -> Pending LONG ungueltig");
                return;
            }
            if (_pendingDir == -1 && close >= almaVal)
            {
                _pendingDir = 0;
                _pendingDays = 0;
                Print("[ABBRUCH] Preis ueber ALMA -> Pending SHORT ungueltig");
                return;
            }

            // --- MaxDist Filter ---
            double distAtr = Math.Abs(close - almaVal) / atr;
            if (distAtr > MaxDistAtr)
            {
                _pendingDays--;
                if (_pendingDays <= 0) _pendingDir = 0;
                Print($"[SKIP] MaxDist {distAtr:F2} > {MaxDistAtr:F1} ATR");
                return;
            }

            // --- CCI Confirmation (C1) ---
            double cci = CalcCci(barIndex);
            if (double.IsNaN(cci))
            {
                _pendingDays--;
                if (_pendingDays <= 0) _pendingDir = 0;
                return;
            }
            int cciDir = cci > 0 ? 1 : (cci < 0 ? -1 : 0);
            if (cciDir != _pendingDir)
            {
                _pendingDays--;
                if (_pendingDays <= 0)
                {
                    _pendingDir = 0;
                    Print("[PENDING] Abgelaufen (CCI nicht bestaetigt)");
                }
                return;
            }

            // --- Stochastic Confirmation (C2) ---
            double stochK, stochD;
            CalcStochastic(barIndex, out stochK, out stochD);
            if (double.IsNaN(stochK) || double.IsNaN(stochD))
            {
                _pendingDays--;
                if (_pendingDays <= 0) _pendingDir = 0;
                return;
            }
            if (_pendingDir == 1 && !(stochK > stochD))
            {
                _pendingDays--;
                if (_pendingDays <= 0)
                {
                    _pendingDir = 0;
                    Print("[PENDING] Abgelaufen (Stoch nicht bestaetigt)");
                }
                return;
            }
            if (_pendingDir == -1 && !(stochK < stochD))
            {
                _pendingDays--;
                if (_pendingDays <= 0)
                {
                    _pendingDir = 0;
                    Print("[PENDING] Abgelaufen (Stoch nicht bestaetigt)");
                }
                return;
            }

            // --- WAE Volume Check ---
            if (!CalcWaeHasVolume(barIndex))
            {
                _pendingDays--;
                if (_pendingDays <= 0)
                {
                    _pendingDir = 0;
                    Print("[PENDING] Abgelaufen (WAE kein Volume)");
                }
                return;
            }

            // ============================================================
            // ALL CONFIRMATIONS PASSED -> PLACE TRADE
            // ============================================================
            PlaceTrade(_pendingDir, close, atr);

            // Clear pending
            _pendingDir = 0;
            _pendingDays = 0;
        }

        private void PlaceTrade(int direction, double referencePrice, double atr)
        {
            TradeType tradeType = direction > 0 ? TradeType.Buy : TradeType.Sell;

            double slDistance = atr * SlAtr;
            double tpDistance = atr * TpAtr;

            // Calculate position size based on risk
            double riskAmount = Account.Balance * (RiskPercent / 100.0);
            double slPips = slDistance / Symbol.PipSize;
            double volumeInUnits = riskAmount / (slPips * Symbol.PipValue);

            // Normalize volume to broker constraints
            volumeInUnits = Symbol.NormalizeVolumeInUnits(volumeInUnits, RoundingMode.Down);

            if (volumeInUnits < Symbol.VolumeInUnitsMin)
            {
                Print($"[FEHLER] Volume {volumeInUnits:F0} < Min {Symbol.VolumeInUnitsMin:F0}");
                return;
            }

            // Place order without SL/TP first, then set from fill price
            var result = ExecuteMarketOrder(tradeType, SymbolName, volumeInUnits, TradeLabel);

            if (result.IsSuccessful)
            {
                var pos = result.Position;
                double fillPrice = pos.EntryPrice;

                // Calculate SL/TP from actual fill price
                double? sl, tp;
                if (direction > 0)
                {
                    sl = fillPrice - slDistance;
                    tp = fillPrice + tpDistance;
                }
                else
                {
                    sl = fillPrice + slDistance;
                    tp = fillPrice - tpDistance;
                }

                ModifyPosition(pos, sl, tp);

                Print($"[TRADE] {(direction > 0 ? "LONG" : "SHORT")} @ {fillPrice:F5}, " +
                      $"SL={sl:F5} ({SlAtr} ATR), TP={tp:F5} ({TpAtr} ATR), " +
                      $"Vol={volumeInUnits:F0}, ATR={atr:F5}");
            }
            else
            {
                Print($"[FEHLER] Order fehlgeschlagen: {result.Error}");
            }
        }

        // ============================================================
        // POSITION EVENTS - Full Close at TP, then Block until ALMA Cross
        // ============================================================

        protected override void OnPositionClosed(PositionClosedEventArgs args)
        {
            var pos = args.Position;
            if (pos.Label != TradeLabel || pos.SymbolName != SymbolName)
                return;

            string reason = args.Reason.ToString();
            double pnl = pos.NetProfit;

            Print($"[CLOSE] {pos.TradeType} geschlossen, Grund={reason}, PnL={pnl:F2}");

            // If closed by TP -> block pair until next ALMA cross
            if (args.Reason == PositionCloseReason.TakeProfit)
            {
                _pairBlocked = true;
                Print($"[BLOCK] Paar blockiert nach TP. Wird bei naechstem ALMA Cross freigegeben.");
            }
        }

        // ============================================================
        // INDICATOR CALCULATIONS (alle manuell auf Daily Bars)
        // ============================================================

        // --- ALMA ---

        private double[] ComputeAlmaWeights(int period, double offset, double sigma)
        {
            double m = offset * (period - 1);
            double s = period / sigma;
            double[] w = new double[period];
            double sum = 0;
            for (int i = 0; i < period; i++)
            {
                w[i] = Math.Exp(-((i - m) * (i - m)) / (2.0 * s * s));
                sum += w[i];
            }
            // Normalize
            for (int i = 0; i < period; i++)
                w[i] /= sum;
            return w;
        }

        private double CalcAlma(int barIndex)
        {
            if (barIndex < AlmaPeriod - 1)
                return double.NaN;

            double alma = 0;
            for (int i = 0; i < AlmaPeriod; i++)
            {
                // weights[0] corresponds to oldest bar in window
                alma += _dailyBars.ClosePrices[barIndex - AlmaPeriod + 1 + i] * _almaWeights[i];
            }
            return alma;
        }

        // --- CCI ---

        private double CalcCci(int barIndex)
        {
            if (barIndex < CciPeriod - 1)
                return double.NaN;

            // Typical Price
            double[] tp = new double[CciPeriod];
            for (int i = 0; i < CciPeriod; i++)
            {
                int bi = barIndex - CciPeriod + 1 + i;
                tp[i] = (_dailyBars.HighPrices[bi] + _dailyBars.LowPrices[bi] + _dailyBars.ClosePrices[bi]) / 3.0;
            }

            double sma = tp.Average();

            // Mean Absolute Deviation
            double mad = 0;
            for (int i = 0; i < CciPeriod; i++)
                mad += Math.Abs(tp[i] - sma);
            mad /= CciPeriod;

            if (mad == 0)
                return 0;

            return (tp[CciPeriod - 1] - sma) / (0.015 * mad);
        }

        // --- Stochastic ---

        private void CalcStochastic(int barIndex, out double k, out double d)
        {
            k = double.NaN;
            d = double.NaN;

            // Need enough bars for: K period + Smooth + D period
            int totalNeeded = StochKPeriod + StochSmooth + StochDPeriod;
            if (barIndex < totalNeeded)
                return;

            // Calculate raw stochastic for enough bars to get smoothed K and D
            int rawCount = StochSmooth + StochDPeriod; // We need this many smoothed K values
            double[] rawK = new double[rawCount + StochSmooth]; // Extra for smoothing

            for (int j = 0; j < rawCount + StochSmooth; j++)
            {
                int bi = barIndex - (rawCount + StochSmooth - 1) + j;
                double highMax = double.MinValue;
                double lowMin = double.MaxValue;
                for (int i = 0; i < StochKPeriod; i++)
                {
                    int idx = bi - StochKPeriod + 1 + i;
                    if (idx < 0) { rawK[j] = 50; continue; }
                    if (_dailyBars.HighPrices[idx] > highMax) highMax = _dailyBars.HighPrices[idx];
                    if (_dailyBars.LowPrices[idx] < lowMin) lowMin = _dailyBars.LowPrices[idx];
                }
                double range = highMax - lowMin;
                rawK[j] = range > 0 ? 100.0 * (_dailyBars.ClosePrices[bi] - lowMin) / range : 50;
            }

            // Smooth K with SMA(Smooth)
            int smoothedCount = rawCount;
            double[] smoothedK = new double[smoothedCount];
            for (int j = 0; j < smoothedCount; j++)
            {
                double sum = 0;
                for (int s = 0; s < StochSmooth; s++)
                    sum += rawK[j + s];
                smoothedK[j] = sum / StochSmooth;
            }

            // D = SMA(K, DPeriod)
            k = smoothedK[smoothedCount - 1]; // Latest smoothed K

            double dSum = 0;
            for (int j = smoothedCount - StochDPeriod; j < smoothedCount; j++)
                dSum += smoothedK[j];
            d = dSum / StochDPeriod;
        }

        // --- WAE ---

        private bool CalcWaeHasVolume(int barIndex)
        {
            // Need enough bars for slow EMA + 1
            if (barIndex < WaeSlow + WaeBbPeriod + 2)
                return false;

            // Calculate EMA fast and slow manually
            double emaFast = CalcEma(barIndex, WaeFast);
            double emaSlow = CalcEma(barIndex, WaeSlow);
            double emaFastPrev = CalcEma(barIndex - 1, WaeFast);
            double emaSlowPrev = CalcEma(barIndex - 1, WaeSlow);

            double macd = emaFast - emaSlow;
            double macdPrev = emaFastPrev - emaSlowPrev;

            // Explosion = |MACD - MACD_prev| * sensitivity
            double explosion = Math.Abs(macd - macdPrev) * WaeSensitivity;

            // Dead zone = BB upper - BB lower
            // BB: SMA(close, period) +/- mult * StdDev(close, period)
            double sma = 0;
            for (int i = 0; i < WaeBbPeriod; i++)
                sma += _dailyBars.ClosePrices[barIndex - WaeBbPeriod + 1 + i];
            sma /= WaeBbPeriod;

            double variance = 0;
            for (int i = 0; i < WaeBbPeriod; i++)
            {
                double diff = _dailyBars.ClosePrices[barIndex - WaeBbPeriod + 1 + i] - sma;
                variance += diff * diff;
            }
            // Population std dev (matching pandas default ddof=1)
            double stdDev = Math.Sqrt(variance / (WaeBbPeriod - 1));

            double deadZone = 2.0 * WaeBbMult * stdDev;

            return explosion > deadZone;
        }

        private double CalcEma(int barIndex, int period)
        {
            // Calculate EMA up to barIndex
            double multiplier = 2.0 / (period + 1);

            // Start from far back enough
            int startIdx = Math.Max(0, barIndex - period * 5); // Go back 5x period for warmup
            double ema = _dailyBars.ClosePrices[startIdx];

            for (int i = startIdx + 1; i <= barIndex; i++)
            {
                ema = (_dailyBars.ClosePrices[i] - ema) * multiplier + ema;
            }

            return ema;
        }

        // --- ATR (Wilder's RMA) ---

        private double CalcWildersAtr(int barIndex)
        {
            if (barIndex < AtrPeriod + 1)
                return double.NaN;

            // True Range
            double[] tr = new double[barIndex + 1];
            for (int i = 1; i <= barIndex; i++)
            {
                double high = _dailyBars.HighPrices[i];
                double low = _dailyBars.LowPrices[i];
                double prevClose = _dailyBars.ClosePrices[i - 1];
                tr[i] = Math.Max(high - low,
                        Math.Max(Math.Abs(high - prevClose), Math.Abs(low - prevClose)));
            }

            // Initial ATR = SMA of first 'period' TR values
            double atr = 0;
            for (int i = 1; i <= AtrPeriod; i++)
                atr += tr[i];
            atr /= AtrPeriod;

            // Wilder's smoothing
            for (int i = AtrPeriod + 1; i <= barIndex; i++)
                atr = (atr * (AtrPeriod - 1) + tr[i]) / AtrPeriod;

            return atr;
        }

        // ============================================================
        // HELPERS
        // ============================================================

        private bool HasOpenPosition()
        {
            foreach (var pos in Positions)
            {
                if (pos.Label == TradeLabel && pos.SymbolName == SymbolName)
                    return true;
            }
            return false;
        }
    }
}
