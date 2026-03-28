// ============================================================
// NNFX Trading Bot v2 - KOMMENTIERTE VERSION
// ============================================================
// Strategie: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE
// SL=0.75 ATR | TP=2.0 ATR (100% Close) | Risk=2% flat
// Pending(7d) | Friday-Pause | MaxDist=3.0 ATR
// News-Filter: Kein Entry am Tag von Zinsentscheidungen/NFP
//   (manuell beachten - nicht automatisch im Bot)
// Nach TP: Paar blockiert bis neuer ALMA Cross
// Entry um 22:15 UTC (nach Spread-Stunde)
// BE wird vom separaten BreakevenBot gehandhabt
//
// Laeuft auf EINEM Symbol (Daily Chart).
// Fuer 23 Paare: 23 Instanzen starten.
//
// ABLAUF:
// 1. Bot startet, berechnet ALMA-Gewichte, holt Daily Bars
// 2. Alle 30 Sekunden (Timer):
//    a) Prueft ob neue Daily Bar geschlossen -> ALMA Cross?
//    b) Um 22:15 UTC -> Prueft Entry-Bedingungen
// 3. Wenn Position durch TP geschlossen -> Paar blockiert
// 4. Naechster ALMA Cross -> Paar freigegeben + neues Pending Signal
// ============================================================

// ============================================================
// IMPORTS
// ============================================================
// "using" in C# = "import" in Java/Python
// System          = Grundklassen (Math, DateTime, etc.)
// System.Linq     = Listen-Operationen (.Average(), etc.)
// cAlgo.API       = cTrader Bot-Framework (Positionen, Orders, etc.)
using System;
using System.Collections.Generic;
using System.Linq;
using cAlgo.API;
using cAlgo.API.Indicators;

// ============================================================
// NAMESPACE & KLASSE
// ============================================================
// C#:    namespace cAlgo.Robots { public class MyBot : Robot { ... } }
// Java:  package cAlgo.Robots;  public class MyBot extends Robot { ... }
// Python: class MyBot(Robot): ...
namespace cAlgo.Robots
{
    // [Robot] = Annotation/Decorator die cTrader sagt: "Das ist ein Bot"
    // AccessRights.None = Bot braucht keinen Datei-/Netzwerkzugriff
    // TimeZone = UTC damit alle Zeitangaben in UTC sind
    [Robot(AccessRights = AccessRights.None, TimeZone = TimeZones.UTC)]
    public class NNFXTradingBot : Robot
    {
        // ============================================================
        // PARAMETER (vom User in cTrader einstellbar)
        // ============================================================
        // [Parameter] = wird im cTrader UI als Eingabefeld angezeigt
        // C# Properties: { get; set; } = automatischer Getter/Setter
        // Java Aequivalent: private int almaPeriod; public int getAlmaPeriod() {...}
        // Python Aequivalent: self.alma_period = 70

        // --- ALMA Baseline ---
        // ALMA = Arnaud Legoux Moving Average
        // Berechnet gewichteten Durchschnitt der letzten N Kerzen
        // Offset bestimmt wo der Schwerpunkt liegt (0.85 = nah am aktuellen Preis)
        // Sigma bestimmt die Breite der Glocke (6 = relativ breit)
        [Parameter("--- ALMA Baseline ---")]
        public string _almaHeader { get; set; }

        [Parameter("ALMA Period", DefaultValue = 70, MinValue = 10)]
        public int AlmaPeriod { get; set; }

        [Parameter("ALMA Offset", DefaultValue = 0.85)]
        public double AlmaOffset { get; set; }

        [Parameter("ALMA Sigma", DefaultValue = 6.0)]
        public double AlmaSigma { get; set; }

        // --- CCI (Commodity Channel Index) = Erste Bestaetigung (C1) ---
        // CCI > 0 = LONG, CCI < 0 = SHORT
        // Misst wie weit der Preis vom Durchschnitt entfernt ist
        [Parameter("--- CCI (C1) ---")]
        public string _cciHeader { get; set; }

        [Parameter("CCI Period", DefaultValue = 20, MinValue = 5)]
        public int CciPeriod { get; set; }

        // --- Stochastic = Zweite Bestaetigung (C2) ---
        // K > D = LONG, K < D = SHORT
        // Misst wo der Preis relativ zum High/Low-Range steht
        // Smooth=5 glaettet die K-Linie (weniger Rauschen)
        [Parameter("--- Stochastic (C2) ---")]
        public string _stochHeader { get; set; }

        [Parameter("Stoch K Period", DefaultValue = 14, MinValue = 5)]
        public int StochKPeriod { get; set; }

        [Parameter("Stoch D Period", DefaultValue = 3, MinValue = 1)]
        public int StochDPeriod { get; set; }

        [Parameter("Stoch Smooth", DefaultValue = 5, MinValue = 1)]
        public int StochSmooth { get; set; }

        // --- WAE (Waddah Attar Explosion) = Volume-Bestaetigung ---
        // Prueft ob genug "Explosion" (Momentum) vorhanden ist
        // Explosion = Differenz zweier EMAs * Sensitivity
        // Dead Zone = Bollinger Band Breite (Minimum fuer Explosion)
        // Trade nur wenn Explosion > Dead Zone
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

        // --- Risk Management ---
        // Risk% = wie viel vom Account-Balance riskiert wird pro Trade
        // SL = Stop Loss in ATR-Einheiten (0.75 = relativ eng)
        // TP = Take Profit in ATR-Einheiten (2.0 = R:R = 1:2.67)
        [Parameter("--- Risk Management ---")]
        public string _riskHeader { get; set; }

        [Parameter("Risk %", DefaultValue = 2.0, MinValue = 0.1, MaxValue = 10.0)]
        public double RiskPercent { get; set; }

        [Parameter("SL (ATR)", DefaultValue = 0.75)]
        public double SlAtr { get; set; }

        [Parameter("TP (ATR)", DefaultValue = 2.0)]
        public double TpAtr { get; set; }

        // --- Entry Filter ---
        // MaxDist: Preis darf nicht zu weit von ALMA entfernt sein
        // PendingWindow: ALMA Cross Signal bleibt X Tage gueltig
        // SkipFriday: Am Freitag wird NICHTS gemacht (kein Cross, kein Entry)
        // EntryHour/Minute: Wann der Entry-Check stattfindet (22:15 UTC = nach NY Close)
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

        // ATR Period fuer alle ATR-Berechnungen (Wilder's RMA, 14 ist Standard)
        [Parameter("ATR Period", DefaultValue = 14)]
        public int AtrPeriod { get; set; }

        // Label das auf alle Trades gesetzt wird (fuer Identifikation)
        // BreakevenBot filtert auch nach diesem Label
        [Parameter("Trade Label", DefaultValue = "NNFX")]
        public string TradeLabel { get; set; }

        // ============================================================
        // STATE (interne Variablen, nicht vom User einstellbar)
        // ============================================================

        // Pending Signal: Wenn ALMA Cross erkannt wird, speichern wir
        // die Richtung (+1=LONG, -1=SHORT) und wie viele Tage noch gueltig
        private int _pendingDir = 0;    // 0 = kein Signal
        private int _pendingDays = 0;   // Countdown

        // Paar-Blocking: Nach TP wird das Paar gesperrt bis neuer ALMA Cross
        // Verhindert schlechte Re-Entries nach einem erfolgreichen Trade
        // Getestet: Ohne Blocking = -2.7% CAGR schlechter
        private bool _pairBlocked = false;

        // ALMA Gewichte: werden einmal beim Start berechnet (Gauss-Glocke)
        // Muessen nicht jedes Mal neu berechnet werden
        private double[] _almaWeights;

        // Daily Bars: cTrader-Objekt das die taeglichen Kerzen enthaelt
        // Wird fuer alle Indikator-Berechnungen verwendet
        private Bars _dailyBars;

        // Verhindert doppelte Verarbeitung des gleichen Bars
        private int _lastProcessedBarIndex = -1;

        // Verhindert doppelten Entry-Check am gleichen Tag
        private bool _entryCheckedToday = false;
        private DateTime _lastEntryCheckDate = DateTime.MinValue;

        // ============================================================
        // LIFECYCLE (Bot Start/Stop)
        // ============================================================

        // OnStart() = wird einmal beim Bot-Start aufgerufen
        // Python Aequivalent: def __init__(self):
        // Java Aequivalent:   public void onStart()
        protected override void OnStart()
        {
            Print("=== NNFX Trading Bot v2 gestartet ===");
            Print($"Symbol: {SymbolName}");
            Print($"ALMA({AlmaPeriod}), CCI({CciPeriod}), Stoch({StochKPeriod},{StochDPeriod},{StochSmooth}), WAE");
            Print($"SL={SlAtr} ATR, TP={TpAtr} ATR, Risk={RiskPercent}%, MaxDist={MaxDistAtr} ATR");
            Print($"Pending={PendingWindow}d, Friday={(!SkipFriday ? "Erlaubt" : "Pause")}");
            Print($"Entry um {EntryHour:D2}:{EntryMinute:D2} UTC");
            Print($"Label: {TradeLabel}");

            // ALMA Gewichte vorberechnen (Gauss-Glocke, aendert sich nicht)
            _almaWeights = ComputeAlmaWeights(AlmaPeriod, AlmaOffset, AlmaSigma);

            // Daily Bars laden (cTrader haelt diese automatisch aktuell)
            _dailyBars = MarketData.GetBars(TimeFrame.Daily);

            // Timer: alle 30 Sekunden pruefen
            // Warum 30s statt 1s? Spart CPU, und wir handeln Daily -> Sekunden sind egal
            Timer.Start(TimeSpan.FromSeconds(30));
        }

        // OnTimer() = wird alle 30 Sekunden aufgerufen (unser Hauptloop)
        // Hier passiert die gesamte Logik:
        // 1. Neue Daily Bar? -> ALMA Cross checken
        // 2. 22:15 UTC? -> Entry-Bedingungen pruefen
        protected override void OnTimer()
        {
            DateTime nowUtc = Server.TimeInUtc;

            // --- 1. Neue Daily Bar geschlossen? ---
            // _dailyBars.Count - 2 = letzte GESCHLOSSENE Bar (nicht die aktuelle/offene)
            // Wenn sich der Index aendert, ist eine neue Bar geschlossen
            int currentBarIndex = _dailyBars.Count - 2;
            if (currentBarIndex > _lastProcessedBarIndex && currentBarIndex >= AlmaPeriod + 10)
            {
                _lastProcessedBarIndex = currentBarIndex;
                CheckForAlmaCross(currentBarIndex);
            }

            // --- 2. Entry-Check um 22:15 UTC ---
            // Warum 22:15? Die Daily Kerze schliesst um ~22:00 UTC (je nach Broker).
            // 15 Minuten Puffer damit der Spread sich normalisiert.
            // _lastEntryCheckDate verhindert doppelten Check am gleichen Tag.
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
        // Prueft ob der Preis die ALMA-Linie gekreuzt hat.
        // Cross = Preis war gestern unter ALMA, heute ueber ALMA (oder umgekehrt)
        // Bei Cross: Pending Signal wird gesetzt (7 Tage gueltig)

        private void CheckForAlmaCross(int barIndex)
        {
            if (barIndex < AlmaPeriod + 1)
                return;

            // Freitag? -> Gesamter Entry-Prozess eingefroren
            // Kein Cross-Check, kein Pending-Decrement, nichts.
            // Grund: Freitags-Pause schuetzt Pending-Signale (getestet: +12% CAGR)
            DateTime barDate = _dailyBars.OpenTimes[barIndex];
            bool isFriday = barDate.DayOfWeek == DayOfWeek.Friday;
            if (SkipFriday && isFriday)
                return;

            // Pending-Days Countdown passiert in TryEntry(), nicht hier
            // (vermeidet doppeltes Dekrementieren)

            // ALMA-Werte fuer heute und gestern berechnen
            double almaNow = CalcAlma(barIndex);
            double almaPrev = CalcAlma(barIndex - 1);
            double closeNow = _dailyBars.ClosePrices[barIndex];
            double closePrev = _dailyBars.ClosePrices[barIndex - 1];

            if (double.IsNaN(almaNow) || double.IsNaN(almaPrev))
                return;

            int crossDir = 0;

            // Bullish Cross: gestern Close <= ALMA, heute Close > ALMA
            if (closePrev <= almaPrev && closeNow > almaNow)
                crossDir = 1;   // LONG Signal
            // Bearish Cross: gestern Close >= ALMA, heute Close < ALMA
            else if (closePrev >= almaPrev && closeNow < almaNow)
                crossDir = -1;  // SHORT Signal

            if (crossDir != 0)
            {
                // WICHTIG: ALMA Cross hebt Paar-Blocking auf!
                // Wenn das Paar nach einem TP blockiert war, wird es jetzt freigegeben.
                // Das ist der einzige Weg ein blockiertes Paar wieder zu oeffnen.
                if (_pairBlocked)
                {
                    _pairBlocked = false;
                    Print($"[UNBLOCK] ALMA Cross -> Paar freigegeben");
                }

                // Neues Pending Signal setzen
                _pendingDir = crossDir;
                _pendingDays = PendingWindow;  // 7 Tage gueltig
                Print($"[SIGNAL] ALMA Cross {(crossDir > 0 ? "LONG" : "SHORT")} erkannt, " +
                      $"Pending fuer {PendingWindow} Tage");
            }
        }

        // ============================================================
        // ENTRY LOGIC
        // ============================================================
        // Wird um 22:15 UTC aufgerufen. Prueft alle Bedingungen:
        // 1. Pending Signal vorhanden?
        // 2. Paar nicht blockiert?
        // 3. Keine offene Position?
        // 4. Nicht Freitag?
        // 5. Preis auf richtiger Seite der ALMA?
        // 6. Nicht zu weit von ALMA (MaxDist)?
        // 7. CCI bestaetigt? (C1)
        // 8. Stochastic bestaetigt? (C2)
        // 9. WAE zeigt Volume?
        // Wenn ALLE 9 Bedingungen erfuellt -> Trade oeffnen

        private void TryEntry()
        {
            // Kein Pending Signal? -> nichts tun
            if (_pendingDir == 0 || _pendingDays <= 0)
                return;

            // Paar blockiert (nach TP, wartet auf ALMA Cross)?
            // -> nicht mal Pending-Days dekrementieren (Cross hebt Blocking auf)
            if (_pairBlocked)
                return;

            // Schon eine Position offen auf diesem Symbol?
            // -> Pending-Days dekrementieren (Signal laeuft ab waehrend Position offen)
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

            // Freitag? -> komplett eingefroren (kein Decrement!)
            if (SkipFriday && Server.TimeInUtc.DayOfWeek == DayOfWeek.Friday)
                return;

            // Letzte geschlossene Daily Bar
            int barIndex = _dailyBars.Count - 2;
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

            // --- Preis auf richtiger Seite der ALMA? ---
            // LONG Pending aber Preis unter ALMA? -> Signal ungueltig (nicht nur abgelaufen!)
            // Das ist ein ABBRUCH, nicht ein Decrement.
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
            // Preis zu weit von ALMA? -> nicht traden (Trend zu weit gelaufen)
            // Aber Signal bleibt gueltig (Decrement, nicht Abbruch)
            double distAtr = Math.Abs(close - almaVal) / atr;
            if (distAtr > MaxDistAtr)
            {
                _pendingDays--;
                if (_pendingDays <= 0) _pendingDir = 0;
                Print($"[SKIP] MaxDist {distAtr:F2} > {MaxDistAtr:F1} ATR");
                return;
            }

            // --- CCI Confirmation (C1) ---
            // CCI > 0 = bullisch, CCI < 0 = baerisch
            // Muss mit Pending-Richtung uebereinstimmen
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
            // LONG: K > D (Momentum aufwaerts)
            // SHORT: K < D (Momentum abwaerts)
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
            // Explosion (Momentum) muss groesser sein als Dead Zone (Minimum)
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
            // ALLE BEDINGUNGEN ERFUELLT -> TRADE OEFFNEN
            // ============================================================
            PlaceTrade(_pendingDir, close, atr);

            // Pending Signal verbraucht
            _pendingDir = 0;
            _pendingDays = 0;
        }

        // ============================================================
        // TRADE PLATZIEREN
        // ============================================================
        // Berechnet Positionsgroesse basierend auf Risk%,
        // oeffnet Market Order, setzt SL/TP vom Fill-Preis.

        private void PlaceTrade(int direction, double referencePrice, double atr)
        {
            // Buy = LONG, Sell = SHORT
            TradeType tradeType = direction > 0 ? TradeType.Buy : TradeType.Sell;

            // SL und TP Distanz in Preiseinheiten
            // Beispiel: ATR=0.0080, SlAtr=0.75 -> slDistance=0.0060
            double slDistance = atr * SlAtr;
            double tpDistance = atr * TpAtr;

            // Positionsgroesse berechnen:
            // riskAmount = wie viel Geld wir maximal verlieren wollen
            // slPips = SL-Distanz in Pips (Broker-Einheit)
            // volume = riskAmount / (slPips * pipValue)
            // Beispiel: Balance=100000, Risk=2%, SL=60 Pips, PipValue=10
            //   -> riskAmount=2000, volume = 2000 / (60*10) = 3.33 Lots
            double riskAmount = Account.Balance * (RiskPercent / 100.0);
            double slPips = slDistance / Symbol.PipSize;
            double volumeInUnits = riskAmount / (slPips * Symbol.PipValue);

            // Broker hat Min/Max/Step fuer Volume -> normalisieren
            volumeInUnits = Symbol.NormalizeVolumeInUnits(volumeInUnits, RoundingMode.Down);

            if (volumeInUnits < Symbol.VolumeInUnitsMin)
            {
                Print($"[FEHLER] Volume {volumeInUnits:F0} < Min {Symbol.VolumeInUnitsMin:F0}");
                return;
            }

            // WICHTIG: Erst Market Order OHNE SL/TP oeffnen,
            // dann SL/TP vom FILL-PREIS berechnen (nicht vom Close-Preis!)
            // Grund: Slippage kann den Fill-Preis verschieben
            var result = ExecuteMarketOrder(tradeType, SymbolName, volumeInUnits, TradeLabel);

            if (result.IsSuccessful)
            {
                var pos = result.Position;
                double fillPrice = pos.EntryPrice;

                // SL/TP vom tatsaechlichen Fill-Preis
                double? sl, tp;
                if (direction > 0)  // LONG
                {
                    sl = fillPrice - slDistance;  // SL unter Entry
                    tp = fillPrice + tpDistance;  // TP ueber Entry
                }
                else  // SHORT
                {
                    sl = fillPrice + slDistance;  // SL ueber Entry
                    tp = fillPrice - tpDistance;  // TP unter Entry
                }

                // SL/TP auf die Position setzen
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
        // POSITION EVENTS - Full Close bei TP, dann Block bis ALMA Cross
        // ============================================================
        // OnPositionClosed wird automatisch von cTrader aufgerufen
        // wenn eine Position geschlossen wird (durch SL, TP, oder manuell).
        //
        // Bei TP-Hit:
        // - Position ist bereits 100% geschlossen (Full Close, vom Broker)
        // - Wir setzen _pairBlocked = true
        // - Paar bleibt blockiert bis naechster ALMA Cross in CheckForAlmaCross()
        // - Das verhindert schlechte Re-Entries nach einem erfolgreichen Trade

        protected override void OnPositionClosed(PositionClosedEventArgs args)
        {
            var pos = args.Position;

            // Nur unsere eigenen Trades (Label + Symbol pruefen)
            if (pos.Label != TradeLabel || pos.SymbolName != SymbolName)
                return;

            string reason = args.Reason.ToString();
            double pnl = pos.NetProfit;

            Print($"[CLOSE] {pos.TradeType} geschlossen, Grund={reason}, PnL={pnl:F2}");

            // TP getroffen -> Paar blockieren
            if (args.Reason == PositionCloseReason.TakeProfit)
            {
                _pairBlocked = true;
                Print($"[BLOCK] Paar blockiert nach TP. Wird bei naechstem ALMA Cross freigegeben.");
            }
            // Bei SL oder manuellem Close: nichts blockieren, Paar ist sofort frei
        }

        // ============================================================
        // INDIKATOR-BERECHNUNGEN
        // ============================================================
        // Alle Indikatoren werden manuell auf den Daily Bars berechnet.
        // cTrader hat zwar eingebaute Indikatoren, aber:
        // - ALMA ist nicht eingebaut
        // - Wir wollen exakte Kontrolle ueber die Berechnung
        // - Muss mit dem Python-Backtest uebereinstimmen

        // --- ALMA (Arnaud Legoux Moving Average) ---
        // Gewichteter Durchschnitt mit Gauss-Glocke als Gewichtung.
        // Offset verschiebt die Glocke (0.85 = Schwerpunkt nah am aktuellen Preis)
        // Sigma bestimmt die Breite (6 = relativ breit = glatt)
        //
        // Formel: ALMA[i] = sum(close[i-j] * weight[j]) fuer j=0..period-1
        // weight[j] = exp(-(j - m)^2 / (2 * s^2)), normalisiert
        // m = offset * (period - 1), s = period / sigma

        private double[] ComputeAlmaWeights(int period, double offset, double sigma)
        {
            double m = offset * (period - 1);   // Schwerpunkt der Glocke
            double s = period / sigma;           // Breite der Glocke
            double[] w = new double[period];
            double sum = 0;
            for (int i = 0; i < period; i++)
            {
                // Gauss-Funktion: e^(-(x-m)^2 / (2*s^2))
                w[i] = Math.Exp(-((i - m) * (i - m)) / (2.0 * s * s));
                sum += w[i];
            }
            // Normalisieren damit Summe = 1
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
                // weights[0] = aelteste Bar, weights[period-1] = neueste Bar
                alma += _dailyBars.ClosePrices[barIndex - AlmaPeriod + 1 + i] * _almaWeights[i];
            }
            return alma;
        }

        // --- CCI (Commodity Channel Index) ---
        // Misst wie weit der "Typical Price" vom SMA entfernt ist,
        // normalisiert durch die Mean Absolute Deviation.
        //
        // TP = (High + Low + Close) / 3
        // CCI = (TP - SMA(TP)) / (0.015 * MAD(TP))
        // 0.015 ist ein Skalierungsfaktor damit ~75% der Werte zwischen -100 und +100 liegen

        private double CalcCci(int barIndex)
        {
            if (barIndex < CciPeriod - 1)
                return double.NaN;

            // Typical Price fuer die letzten CciPeriod Bars
            double[] tp = new double[CciPeriod];
            for (int i = 0; i < CciPeriod; i++)
            {
                int bi = barIndex - CciPeriod + 1 + i;
                tp[i] = (_dailyBars.HighPrices[bi] + _dailyBars.LowPrices[bi] + _dailyBars.ClosePrices[bi]) / 3.0;
            }

            double sma = tp.Average();  // .Average() kommt von System.Linq

            // Mean Absolute Deviation (nicht Standard-Abweichung!)
            double mad = 0;
            for (int i = 0; i < CciPeriod; i++)
                mad += Math.Abs(tp[i] - sma);
            mad /= CciPeriod;

            if (mad == 0)
                return 0;

            return (tp[CciPeriod - 1] - sma) / (0.015 * mad);
        }

        // --- Stochastic Oscillator ---
        // Berechnet wo der Close relativ zum High/Low-Range steht.
        //
        // Raw K = 100 * (Close - Lowest Low) / (Highest High - Lowest Low)
        // Smoothed K = SMA(Raw K, Smooth)  <- das ist unser K
        // D = SMA(Smoothed K, D Period)
        //
        // K > D = Aufwaertstrend (LONG)
        // K < D = Abwaertstrend (SHORT)

        private void CalcStochastic(int barIndex, out double k, out double d)
        {
            k = double.NaN;
            d = double.NaN;

            int totalNeeded = StochKPeriod + StochSmooth + StochDPeriod;
            if (barIndex < totalNeeded)
                return;

            // Genug Raw-K Werte berechnen fuer Smoothing + D
            int rawCount = StochSmooth + StochDPeriod;
            double[] rawK = new double[rawCount + StochSmooth];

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

            // K glaetten mit SMA(Smooth)
            int smoothedCount = rawCount;
            double[] smoothedK = new double[smoothedCount];
            for (int j = 0; j < smoothedCount; j++)
            {
                double sum = 0;
                for (int s = 0; s < StochSmooth; s++)
                    sum += rawK[j + s];
                smoothedK[j] = sum / StochSmooth;
            }

            // K = letzter geglaetteter Wert
            k = smoothedK[smoothedCount - 1];

            // D = SMA der letzten D-Period K-Werte
            double dSum = 0;
            for (int j = smoothedCount - StochDPeriod; j < smoothedCount; j++)
                dSum += smoothedK[j];
            d = dSum / StochDPeriod;
        }

        // --- WAE (Waddah Attar Explosion) ---
        // Misst ob genug Momentum/Volume vorhanden ist.
        //
        // Explosion = |MACD_heute - MACD_gestern| * Sensitivity
        // Dead Zone = 2 * BB_Mult * StdDev (Bollinger Band Breite)
        //
        // Trade nur wenn Explosion > Dead Zone
        // = "Der MACD bewegt sich staerker als die normale Volatilitaet"

        private bool CalcWaeHasVolume(int barIndex)
        {
            if (barIndex < WaeSlow + WaeBbPeriod + 2)
                return false;

            // MACD = Fast EMA - Slow EMA (heute und gestern)
            double emaFast = CalcEma(barIndex, WaeFast);
            double emaSlow = CalcEma(barIndex, WaeSlow);
            double emaFastPrev = CalcEma(barIndex - 1, WaeFast);
            double emaSlowPrev = CalcEma(barIndex - 1, WaeSlow);

            double macd = emaFast - emaSlow;
            double macdPrev = emaFastPrev - emaSlowPrev;

            // Explosion = Veraenderung des MACD * Sensitivity
            double explosion = Math.Abs(macd - macdPrev) * WaeSensitivity;

            // Dead Zone = Bollinger Band Breite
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
            double stdDev = Math.Sqrt(variance / (WaeBbPeriod - 1));

            double deadZone = 2.0 * WaeBbMult * stdDev;

            return explosion > deadZone;
        }

        // EMA (Exponential Moving Average) Hilfsberechnung
        // Formel: EMA[i] = Close[i] * mult + EMA[i-1] * (1 - mult)
        // mult = 2 / (period + 1)
        private double CalcEma(int barIndex, int period)
        {
            double multiplier = 2.0 / (period + 1);
            int startIdx = Math.Max(0, barIndex - period * 5); // 5x period Warmup
            double ema = _dailyBars.ClosePrices[startIdx];

            for (int i = startIdx + 1; i <= barIndex; i++)
            {
                ema = (_dailyBars.ClosePrices[i] - ema) * multiplier + ema;
            }
            return ema;
        }

        // --- ATR (Average True Range, Wilder's RMA) ---
        // True Range = max(High-Low, |High-PrevClose|, |Low-PrevClose|)
        // ATR = Wilder's smoothing: ATR = (ATR_prev * (period-1) + TR) / period
        //
        // Wilder's RMA ist NICHT dasselbe wie ein normaler SMA/EMA!
        // Es ist traeger und glaetter.
        // Python Aequivalent: pandas ta.atr() mit method='rma'

        private double CalcWildersAtr(int barIndex)
        {
            if (barIndex < AtrPeriod + 1)
                return double.NaN;

            // True Range fuer alle Bars berechnen
            double[] tr = new double[barIndex + 1];
            for (int i = 1; i <= barIndex; i++)
            {
                double high = _dailyBars.HighPrices[i];
                double low = _dailyBars.LowPrices[i];
                double prevClose = _dailyBars.ClosePrices[i - 1];
                tr[i] = Math.Max(high - low,
                        Math.Max(Math.Abs(high - prevClose), Math.Abs(low - prevClose)));
            }

            // Erster ATR = einfacher Durchschnitt der ersten N True Ranges
            double atr = 0;
            for (int i = 1; i <= AtrPeriod; i++)
                atr += tr[i];
            atr /= AtrPeriod;

            // Dann Wilder's Smoothing (RMA)
            for (int i = AtrPeriod + 1; i <= barIndex; i++)
                atr = (atr * (AtrPeriod - 1) + tr[i]) / AtrPeriod;

            return atr;
        }

        // ============================================================
        // HELPERS
        // ============================================================

        // Prueft ob wir eine offene Position auf diesem Symbol haben
        // Positions = cTrader-Collection aller offenen Positionen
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
