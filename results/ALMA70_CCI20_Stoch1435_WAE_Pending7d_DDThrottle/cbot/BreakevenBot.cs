// ============================================================
// NNFX Breakeven Bot v3
// - Verschiebt SL auf Breakeven (Entry - 0.05 ATR Buffer)
//   wenn der Preis 0.10 ATR in Gewinnrichtung laeuft
// - Session-Filter: BE wird NUR zwischen 06:00-24:00 UTC aktiviert
//   (Asia Session 00:00-06:00 erzeugt zu viele False-Triggers)
// - Spread-Spike-Schutz: Waehrend Rollover-Zeit (21:30-00:30 UTC)
//   wird der SL temporaer auf Entry +/- SpikePuffer gesetzt,
//   damit Spread-Spikes den Trade nicht ausstoppen
// ============================================================

using System;
using System.Collections.Generic;
using System.Linq;
using cAlgo.API;
using cAlgo.API.Indicators;

namespace cAlgo.Robots
{
    [Robot(AccessRights = AccessRights.None, TimeZone = TimeZones.UTC)]
    public class BreakevenBot : Robot
    {
        [Parameter("ATR Period", DefaultValue = 14)]
        public int AtrPeriod { get; set; }

        [Parameter("BE Trigger (ATR)", DefaultValue = 0.10)]
        public double BeTriggerAtr { get; set; }

        [Parameter("BE Buffer (ATR)", DefaultValue = 0.05)]
        public double BeBufferAtr { get; set; }

        [Parameter("Spread Buffer Multiplier", DefaultValue = 1.5)]
        public double SpreadBufferMultiplier { get; set; }

        [Parameter("BE Session Start (Stunde UTC)", DefaultValue = 6, MinValue = 0, MaxValue = 24)]
        public int BeSessionStart { get; set; }

        [Parameter("BE Session Ende (Stunde UTC)", DefaultValue = 24, MinValue = 0, MaxValue = 24)]
        public int BeSessionEnd { get; set; }

        [Parameter("Spike-Schutz Puffer (Pips)", DefaultValue = 40)]
        public double SpikeBufferPips { get; set; }

        [Parameter("Spike-Start (Stunde UTC)", DefaultValue = 21.5, MinValue = 0, MaxValue = 24)]
        public double SpikeStartHour { get; set; }

        [Parameter("Spike-Ende (Stunde UTC)", DefaultValue = 0.5, MinValue = 0, MaxValue = 24)]
        public double SpikeEndHour { get; set; }

        [Parameter("Comment/Label Filter", DefaultValue = "")]
        public string LabelFilter { get; set; }

        private HashSet<int> _beTriggered = new HashSet<int>();
        private HashSet<int> _spikeProtected = new HashSet<int>();

        protected override void OnStart()
        {
            Print("=== NNFX Breakeven Bot v3 gestartet ===");
            Print($"ATR Period: {AtrPeriod}");
            Print($"BE Trigger: {BeTriggerAtr} ATR, Buffer: {BeBufferAtr} ATR");
            Print($"BE Session: {BeSessionStart}:00 - {BeSessionEnd}:00 UTC");
            Print($"Spread Buffer: {SpreadBufferMultiplier}x Spread");
            Print($"Spike-Schutz: {SpikeStartHour:F1}h - {SpikeEndHour:F1}h UTC, Puffer={SpikeBufferPips} Pips");
            Print($"Label Filter: {(string.IsNullOrEmpty(LabelFilter) ? "ALLE Positionen" : LabelFilter)}");
        }

        protected override void OnTick()
        {
            bool isSpikeTime = IsSpiketime();
            bool isBeSession = IsBeSession();

            foreach (var position in Positions)
            {
                if (!string.IsNullOrEmpty(LabelFilter) && position.Label != LabelFilter)
                    continue;

                ProcessPosition(position, isSpikeTime, isBeSession);
            }

            CleanupClosedPositions();
        }

        private bool IsBeSession()
        {
            int nowHour = Server.TimeInUtc.Hour;

            if (BeSessionStart <= BeSessionEnd)
            {
                return nowHour >= BeSessionStart && nowHour < BeSessionEnd;
            }
            else
            {
                return nowHour >= BeSessionStart || nowHour < BeSessionEnd;
            }
        }

        private bool IsSpiketime()
        {
            double nowHour = Server.TimeInUtc.Hour + Server.TimeInUtc.Minute / 60.0;

            if (SpikeStartHour <= SpikeEndHour)
            {
                return nowHour >= SpikeStartHour && nowHour < SpikeEndHour;
            }
            else
            {
                return nowHour >= SpikeStartHour || nowHour < SpikeEndHour;
            }
        }

        private void ProcessPosition(Position position, bool isSpikeTime, bool isBeSession)
        {
            int posId = position.Id;

            var symbol = Symbols.GetSymbol(position.SymbolName);
            if (symbol == null)
                return;

            double entryPrice = position.EntryPrice;
            double currentSl = position.StopLoss ?? 0;

            // ============================================================
            // SPIKE-SCHUTZ: SL temporaer wegbewegen waehrend Spike-Zeit
            // ============================================================
            if (_beTriggered.Contains(posId))
            {
                double spikeBuffer = SpikeBufferPips * symbol.PipSize;

                if (isSpikeTime)
                {
                    double spikeSl;
                    if (position.TradeType == TradeType.Buy)
                    {
                        spikeSl = entryPrice - spikeBuffer;
                        if (currentSl > spikeSl)
                        {
                            var result = ModifyPosition(position, spikeSl, position.TakeProfit);
                            if (result.IsSuccessful)
                            {
                                Print($"[SPIKE-SCHUTZ] {position.SymbolName} LONG: SL {currentSl:F5} -> {spikeSl:F5}");
                                _spikeProtected.Add(posId);
                            }
                        }
                    }
                    else
                    {
                        spikeSl = entryPrice + spikeBuffer;
                        if (currentSl != 0 && currentSl < spikeSl)
                        {
                            var result = ModifyPosition(position, spikeSl, position.TakeProfit);
                            if (result.IsSuccessful)
                            {
                                Print($"[SPIKE-SCHUTZ] {position.SymbolName} SHORT: SL {currentSl:F5} -> {spikeSl:F5}");
                                _spikeProtected.Add(posId);
                            }
                        }
                    }
                    return;
                }
                else if (_spikeProtected.Contains(posId))
                {
                    // Spike-Zeit vorbei: SL zurueck auf normales BE-Level (Entry - BufferATR)
                    double dailyAtr = GetDailyAtr(position.SymbolName);
                    double beBuffer = dailyAtr > 0 ? BeBufferAtr * dailyAtr : symbol.Spread * SpreadBufferMultiplier;
                    double beLevel;

                    if (position.TradeType == TradeType.Buy)
                    {
                        beLevel = entryPrice - beBuffer;
                        if (currentSl < beLevel)
                        {
                            var result = ModifyPosition(position, beLevel, position.TakeProfit);
                            if (result.IsSuccessful)
                            {
                                Print($"[SPIKE-ENDE] {position.SymbolName} LONG: SL {currentSl:F5} -> {beLevel:F5} (zurueck auf BE)");
                            }
                        }
                    }
                    else
                    {
                        beLevel = entryPrice + beBuffer;
                        if (currentSl > beLevel)
                        {
                            var result = ModifyPosition(position, beLevel, position.TakeProfit);
                            if (result.IsSuccessful)
                            {
                                Print($"[SPIKE-ENDE] {position.SymbolName} SHORT: SL {currentSl:F5} -> {beLevel:F5} (zurueck auf BE)");
                            }
                        }
                    }
                    _spikeProtected.Remove(posId);
                    return;
                }
            }

            // ============================================================
            // NORMALE BE-LOGIK
            // - Nur ausserhalb Spike-Zeit
            // - Nur innerhalb BE-Session (06:00-24:00 UTC)
            // ============================================================
            if (isSpikeTime)
                return;

            if (!isBeSession)
                return;

            if (_beTriggered.Contains(posId))
                return;

            // Daily ATR berechnen
            double atr = GetDailyAtr(position.SymbolName);
            if (atr <= 0)
                return;

            double triggerDistance = BeTriggerAtr * atr;
            double bufferDistance = BeBufferAtr * atr;

            if (position.TradeType == TradeType.Buy)
            {
                // BE-Level = Entry - 0.05 ATR (statt Entry - Spread*1.5)
                double beLevel = entryPrice - bufferDistance;

                if (currentSl >= beLevel)
                {
                    _beTriggered.Add(posId);
                    return;
                }

                double triggerLevel = entryPrice + triggerDistance;
                if (symbol.Bid >= triggerLevel)
                {
                    var result = ModifyPosition(position, beLevel, position.TakeProfit);
                    if (result.IsSuccessful)
                    {
                        Print($"[BE] {position.SymbolName} LONG: SL -> {beLevel:F5} " +
                              $"(Entry={entryPrice:F5}, ATR={atr:F5}, Buffer={bufferDistance:F5})");
                        _beTriggered.Add(posId);
                    }
                    else
                    {
                        Print($"[FEHLER] {position.SymbolName}: {result.Error}");
                    }
                }
            }
            else
            {
                double beLevel = entryPrice + bufferDistance;

                if (currentSl != 0 && currentSl <= beLevel)
                {
                    _beTriggered.Add(posId);
                    return;
                }

                double triggerLevel = entryPrice - triggerDistance;
                if (symbol.Ask <= triggerLevel)
                {
                    var result = ModifyPosition(position, beLevel, position.TakeProfit);
                    if (result.IsSuccessful)
                    {
                        Print($"[BE] {position.SymbolName} SHORT: SL -> {beLevel:F5} " +
                              $"(Entry={entryPrice:F5}, ATR={atr:F5}, Buffer={bufferDistance:F5})");
                        _beTriggered.Add(posId);
                    }
                    else
                    {
                        Print($"[FEHLER] {position.SymbolName}: {result.Error}");
                    }
                }
            }
        }

        private double GetDailyAtr(string symbolName)
        {
            var dailyBars = MarketData.GetBars(TimeFrame.Daily, symbolName);
            if (dailyBars == null || dailyBars.Count < AtrPeriod + 1)
                return 0;
            return CalculateWildersAtr(dailyBars, AtrPeriod);
        }

        private void CleanupClosedPositions()
        {
            var openIds = new HashSet<int>();
            foreach (var pos in Positions)
                openIds.Add(pos.Id);

            _beTriggered.RemoveWhere(id => !openIds.Contains(id));
            _spikeProtected.RemoveWhere(id => !openIds.Contains(id));
        }

        private double CalculateWildersAtr(Bars bars, int period)
        {
            int count = bars.Count;
            if (count < period + 1)
                return 0;

            double[] tr = new double[count];
            for (int i = 1; i < count; i++)
            {
                double high = bars.HighPrices[i];
                double low = bars.LowPrices[i];
                double prevClose = bars.ClosePrices[i - 1];
                tr[i] = Math.Max(high - low, Math.Max(Math.Abs(high - prevClose), Math.Abs(low - prevClose)));
            }

            double atr = 0;
            for (int i = 1; i <= period; i++)
                atr += tr[i];
            atr /= period;

            for (int i = period + 1; i < count; i++)
                atr = (atr * (period - 1) + tr[i]) / period;

            return atr;
        }

        protected override void OnStop()
        {
            Print("=== NNFX Breakeven Bot v3 gestoppt ===");
        }
    }
}
