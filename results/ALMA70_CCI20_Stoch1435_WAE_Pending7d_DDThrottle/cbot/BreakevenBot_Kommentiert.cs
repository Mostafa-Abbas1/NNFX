// ============================================================
// NNFX Breakeven Bot v3
// - Verschiebt SL auf Breakeven (Entry - 0.05 ATR Buffer)
//   wenn der Preis 0.10 ATR in Gewinnrichtung laeuft
// - NEU v3: Session-Filter: BE wird NUR zwischen 06:00-24:00 UTC
//   aktiviert. Asia Session (00-06 UTC) erzeugt 87.5% aller
//   falschen BE-Triggers (Backtesting-Ergebnis mit 1H-Daten)
// - NEU v3: SL-Buffer = 0.05 ATR statt Spread-basiert
//   -> BE-Level = Entry - 0.05*ATR (LONG) bzw Entry + 0.05*ATR (SHORT)
// - Spread-Spike-Schutz waehrend Rollover-Zeit (21:30-00:30 UTC)
//   SL wird temporaer wegbewegt um Spike-Stopps zu vermeiden
// ============================================================

// ============================================================
// IMPORTS
// ============================================================
// "using" in C# = "import" in Java
// Beispiel Java: import java.lang.Math;
// Beispiel C#:   using System;
using System;                          // Grundlegende Klassen (Math, Console, etc.) - wie java.lang.*
using System.Collections.Generic;      // HashSet<T>, Dictionary<K,V> etc. - wie java.util.*
using System.Linq;                     // LINQ = Listen-Operationen (filter, map, etc.) - wie Java Streams
using cAlgo.API;                       // cTrader Bot-API: Positionen, Orders, Symbole
using cAlgo.API.Indicators;            // cTrader Indikatoren (ATR, MA, etc.)

// ============================================================
// NAMESPACE = PACKAGE
// ============================================================
// "namespace" in C# = "package" in Java
// Java:  package cAlgo.Robots;
// C#:    namespace cAlgo.Robots { ... }
namespace cAlgo.Robots
{
    // ============================================================
    // ANNOTATION / ATTRIBUT
    // ============================================================
    // C# benutzt [eckige Klammern] fuer Attribute
    // Java benutzt @Annotations
    //
    // Java-Equivalent waere sowas wie:
    //   @Robot(accessRights = AccessRights.NONE, timeZone = TimeZones.UTC)
    //
    // AccessRights.None = Bot braucht KEINEN Internet/Datei-Zugriff (sicherer)
    // TimeZone = UTC damit alle Zeitberechnungen einheitlich sind
    [Robot(AccessRights = AccessRights.None, TimeZone = TimeZones.UTC)]

    // ============================================================
    // KLASSEN-DEFINITION
    // ============================================================
    // VERERBUNG:
    //   Java:  public class BreakevenBot extends Robot
    //   C#:    public class BreakevenBot : Robot
    //

    // "Robot" ist die cTrader-Basisklasse fuer alle Bots
    // Sie gibt uns Zugriff auf:
    //   - Positions      (alle offenen Trades)
    //   - MarketData     (historische Kursdaten)
    //   - Print()        (Log-Ausgabe)
    //   - ModifyPosition() (SL/TP aendern)
    //   - Server.TimeInUtc (aktuelle Server-Zeit in UTC)
    public class BreakevenBot : Robot
    {
        // ============================================================
        // PROPERTIES = GETTER/SETTER (aber viel kuerzer als Java!)
        // ============================================================
        // In Java braucht man fuer ein konfigurierbares Feld 7+ Zeilen:
        //
        //   private int atrPeriod = 14;
        //   public int getAtrPeriod() { return atrPeriod; }
        //   public void setAtrPeriod(int value) { this.atrPeriod = value; }
        //
        // In C# reicht EINE Zeile mit "Auto-Property":
        //   public int AtrPeriod { get; set; }
        //
        // Das "{ get; set; }" generiert automatisch den getter und setter.
        // Der [Parameter]-Attribut sagt cTrader: "Zeige ein Eingabefeld im UI"
        //
        // NAMENSKONVENTION:
        //   Java:  atrPeriod  (camelCase fuer Properties)
        //   C#:    AtrPeriod  (PascalCase fuer Properties - erster Buchstabe GROSS)

        [Parameter("ATR Period", DefaultValue = 14)]
        public int AtrPeriod { get; set; }
        // ^ ATR Berechnungsperiode - Wilder's RMA mit 14 Tagen (wie in unserem Backtest)

        [Parameter("BE Trigger (ATR)", DefaultValue = 0.10)]
        public double BeTriggerAtr { get; set; }
        // ^ Wenn Preis 0.10 * ATR in Profit geht -> SL wird verschoben
        //   Beispiel EURUSD: ATR = 0.0060 -> Trigger bei 0.0006 Preisbewegung

        [Parameter("BE Buffer (ATR)", DefaultValue = 0.05)]
        public double BeBufferAtr { get; set; }
        // ^ NEU v3: SL-Buffer nach BE-Trigger, ATR-basiert statt Spread-basiert
        //   BE-Level = Entry - 0.05*ATR (LONG) bzw Entry + 0.05*ATR (SHORT)
        //   Beispiel EURUSD: ATR = 0.0060 -> Buffer = 0.0003 (3 Pips)
        //   Gibt dem Trade etwas Luft statt exakt auf Entry zu stoppen
        //
        //   WARUM 0.05 ATR statt Spread-basiert?
        //   - ATR-basiert skaliert automatisch mit Volatilitaet
        //   - Spread-basiert waere zu eng bei volatilen Paaren (GBP, JPY)
        //   - Backtesting mit 1H-Daten: 0.05 ATR war optimal (C/D=1.40)

        [Parameter("Spread Buffer Multiplier", DefaultValue = 1.5)]
        public double SpreadBufferMultiplier { get; set; }
        // ^ Fallback-Buffer falls ATR nicht verfuegbar: Spread * 1.5

        [Parameter("BE Session Start (Stunde UTC)", DefaultValue = 6, MinValue = 0, MaxValue = 24)]
        public int BeSessionStart { get; set; }
        // ^ NEU v3: BE wird erst ab dieser Stunde aktiviert
        //   Default: 6 = 06:00 UTC (nach Asia Session)
        //
        //   WARUM 06:00?
        //   87.5% aller falschen BE-Triggers passieren in Asia (00-06 UTC)
        //   47.2% allein in der 00:00-Kerze!
        //   Asia hat niedrige Liquiditaet -> Preis wackelt um Entry-Bereich
        //   -> BE wird getriggert -> Preis kommt zurueck -> Trade ausgestoppt
        //   -> Danach geht der Preis in unsere Richtung (zum TP) = verlorener Gewinn

        [Parameter("BE Session Ende (Stunde UTC)", DefaultValue = 24, MinValue = 0, MaxValue = 24)]
        public int BeSessionEnd { get; set; }
        // ^ NEU v3: BE wird bis zu dieser Stunde aktiviert
        //   Default: 24 = 24:00 UTC = Mitternacht (ganzer London+NY Tag)
        //
        //   Getestete Alternativen (429 Konfigurationen):
        //   06-24: C/D=1.40 (BEST), 06-23: 1.39, 04-24: 1.38, 07-24: 1.32

        [Parameter("Spike-Schutz Puffer (Pips)", DefaultValue = 40)]
        public double SpikeBufferPips { get; set; }
        // ^ Wie weit der SL waehrend Spike-Zeit vom Entry entfernt wird
        //   40 Pips = grosszuegig, ueberlebt die meisten Spread-Spikes
        //   Worst Case: Trade verliert 40 Pips statt 0 (besser als voller SL!)

        [Parameter("Spike-Start (Stunde UTC)", DefaultValue = 21.5, MinValue = 0, MaxValue = 24)]
        public double SpikeStartHour { get; set; }
        // ^ Beginn der Spike-Schutz-Zeit (21.5 = 21:30 UTC)
        //   MinValue/MaxValue = Eingabe-Validation im cTrader UI

        [Parameter("Spike-Ende (Stunde UTC)", DefaultValue = 0.5, MinValue = 0, MaxValue = 24)]
        public double SpikeEndHour { get; set; }
        // ^ Ende der Spike-Schutz-Zeit (0.5 = 00:30 UTC)

        [Parameter("Comment/Label Filter", DefaultValue = "")]
        public string LabelFilter { get; set; }
        // ^ Optional: nur Trades mit diesem Label bearbeiten (leer = ALLE)

        // ============================================================
        // PRIVATE FELDER - HashSet fuer Tracking
        // ============================================================
        // HashSet<int> in C# = HashSet<Integer> in Java
        // (C# kann primitive Typen direkt in Generics nutzen, Java braucht Wrapper)
        //
        // Java:  private HashSet<Integer> beTriggered = new HashSet<>();
        // C#:    private HashSet<int> _beTriggered = new HashSet<int>();
        //
        // NAMENSKONVENTION:
        //   C# private Felder: _camelCase (Unterstrich-Prefix)
        //   Java private Felder: camelCase (ohne Unterstrich)

        private HashSet<int> _beTriggered = new HashSet<int>();
        // ^ Merkt sich welche Positionen (per ID) bereits auf BE stehen
        //   Damit wir nicht jedes Tick neu pruefen ob BE schon gesetzt wurde

        private HashSet<int> _spikeProtected = new HashSet<int>();
        // ^ Merkt sich welche Positionen gerade im Spike-Schutz-Modus sind
        //   Damit wir nach der Spike-Zeit den SL wieder zuruecksetzen koennen

        // ============================================================
        // OnStart() - wird EINMAL aufgerufen wenn Bot startet
        // ============================================================
        // OVERRIDE:
        //   Java:  @Override protected void onStart()
        //   C#:    protected override void OnStart()
        //
        // In C# steht "override" VOR dem Rueckgabetyp (void)
        // In Java steht @Override als Annotation UEBER der Methode
        protected override void OnStart()
        {
            // Print() = wie System.out.println() in Java
            // Schreibt ins cTrader Log-Fenster (Tab "Log" unten im UI)
            Print("=== NNFX Breakeven Bot v3 gestartet ===");

            // STRING INTERPOLATION:
            //   Java:  String.format("ATR Period: %d", atrPeriod)
            //   C#:    $"ATR Period: {AtrPeriod}"
            //
            // Das $-Zeichen vor dem String aktiviert Interpolation
            // {Variable} wird direkt in den String eingefuegt
            Print($"ATR Period: {AtrPeriod}");
            Print($"BE Trigger: {BeTriggerAtr} ATR, Buffer: {BeBufferAtr} ATR");
            Print($"BE Session: {BeSessionStart}:00 - {BeSessionEnd}:00 UTC");
            Print($"Spread Buffer: {SpreadBufferMultiplier}x Spread (Fallback)");

            // :F1 = Format mit 1 Nachkommastelle
            //   Java:  String.format("%.1f", spikeStartHour)
            //   C#:    $"{SpikeStartHour:F1}"
            Print($"Spike-Schutz: {SpikeStartHour:F1}h - {SpikeEndHour:F1}h UTC, Puffer={SpikeBufferPips} Pips");

            // TERNARY + string.IsNullOrEmpty():
            //   Java:  StringUtils.isEmpty(labelFilter) ? "ALLE" : labelFilter
            //   C#:    string.IsNullOrEmpty(LabelFilter) ? "ALLE" : LabelFilter
            Print($"Label Filter: {(string.IsNullOrEmpty(LabelFilter) ? "ALLE Positionen" : LabelFilter)}");
        }

        // ============================================================
        // OnTick() - wird bei JEDER PREISAENDERUNG aufgerufen (~1x/Sekunde)
        // ============================================================
        // Das ist das HERZSTUECK des Bots
        // Jedes Mal wenn sich ein Preis aendert, prueft der Bot alle offenen Trades
        protected override void OnTick()
        {
            // Einmal pro Tick zeitbasierte Flags berechnen
            // (statt fuer jede Position einzeln - effizienter)
            bool isSpikeTime = IsSpiketime();
            bool isBeSession = IsBeSession();

            // "Positions" = Property der Robot-Klasse (geerbt)
            // Enthaelt alle aktuell offenen Positionen des Accounts
            //
            // FOREACH:
            //   Java:  for (Position position : positions)
            //   C#:    foreach (var position in Positions)
            //
            // "var" = automatische Typ-Erkennung (wie "var" in Java 10+)
            foreach (var position in Positions)
            {
                // Filter: wenn LabelFilter gesetzt, nur passende Trades
                if (!string.IsNullOrEmpty(LabelFilter) && position.Label != LabelFilter)
                    continue;

                ProcessPosition(position, isSpikeTime, isBeSession);
            }

            // Aufraemen - entferne IDs von geschlossenen Positionen
            // Ohne das wuerden die HashSets endlos wachsen
            CleanupClosedPositions();
        }

        // ============================================================
        // NEU v3: IsBeSession() - Prueft ob BE-Verschiebung erlaubt ist
        // ============================================================
        // BE wird nur zwischen BeSessionStart und BeSessionEnd aktiviert.
        // Default: 06:00-24:00 UTC = London + New York Sessions
        //
        // WARUM?
        // 1H-Backtesting ueber 28 Paare und 15 Jahre zeigte:
        // - 574 Trades waren im Daily-Backtest Gewinner aber im 1H-Backtest BE-Stops
        // - 87.5% dieser False-Triggers passieren zwischen 00:00-06:00 UTC (Asia)
        // - Asia Session hat niedrige Liquiditaet -> Preis-Noise um Entry-Bereich
        // - Session-Filter 06-24 UTC: CAGR/DD = 1.40 (beste von 429 getesteten Configs)
        private bool IsBeSession()
        {
            // Ganze Stunde reicht hier (kein Dezimal noetig wie bei Spike)
            int nowHour = Server.TimeInUtc.Hour;

            // Gleiche Mitternachts-Logik wie bei IsSpiketime()
            if (BeSessionStart <= BeSessionEnd)
            {
                // Normal: z.B. 06-24 -> true wenn 6 <= hour < 24
                return nowHour >= BeSessionStart && nowHour < BeSessionEnd;
            }
            else
            {
                // Ueber Mitternacht: z.B. 22-06 -> true wenn >= 22 ODER < 6
                return nowHour >= BeSessionStart || nowHour < BeSessionEnd;
            }
        }

        // ============================================================
        // IsSpiketime() - Prueft ob wir in der Spread-Spike-Zone sind
        // ============================================================
        // Rollover-Zeit = wenn der Broker-Tag wechselt (~22:00-00:00 UTC)
        // In dieser Zeit springen Spreads oft auf das 5-10fache!
        //
        // Beispiel EURUSD normal: 0.1-0.3 Pips
        // Beispiel EURUSD Rollover: 1.5-5.0 Pips
        // -> Ein Trade auf BE wird sofort gestoppt!
        private bool IsSpiketime()
        {
            // Server.TimeInUtc = aktuelle UTC-Zeit des cTrader-Servers
            // .Hour = ganze Stunde (0-23), .Minute = Minute (0-59)
            // Umrechnung in Dezimal: 21:30 = 21 + 30/60 = 21.5
            double nowHour = Server.TimeInUtc.Hour + Server.TimeInUtc.Minute / 60.0;

            // ZWEI FAELLE:
            //
            // Fall 1: Start < Ende (z.B. 02:00 - 05:00)
            //   -> Normal: nowHour muss zwischen Start und Ende sein
            //
            // Fall 2: Start > Ende (z.B. 21:30 - 00:30) = UEBER MITTERNACHT
            //   -> nowHour >= 21.5 ODER nowHour < 0.5
            if (SpikeStartHour <= SpikeEndHour)
            {
                return nowHour >= SpikeStartHour && nowHour < SpikeEndHour;
            }
            else
            {
                return nowHour >= SpikeStartHour || nowHour < SpikeEndHour;
            }
        }

        // ============================================================
        // ProcessPosition() - Hauptlogik fuer EINE offene Position
        // ============================================================
        // NEU v3: Nimmt isBeSession als zusaetzlichen Parameter
        //
        // ABLAUF:
        // 1. Falls Trade schon auf BE + Spike-Zeit -> SL temporaer wegbewegen
        // 2. Falls Trade schon auf BE + Spike vorbei -> SL zurueck auf BE
        // 3. Falls Spike-Zeit -> nichts tun (kein neues BE)
        // 4. Falls NICHT in BE-Session (vor 06:00 UTC) -> nichts tun
        // 5. Sonst: Pruefen ob BE-Trigger erreicht -> SL verschieben
        private void ProcessPosition(Position position, bool isSpikeTime, bool isBeSession)
        {
            int posId = position.Id;

            // Symbol-Infos holen (Spread, PipSize, etc.)
            var symbol = Symbols.GetSymbol(position.SymbolName);
            if (symbol == null)
                return;

            double entryPrice = position.EntryPrice;

            // NULLABLE TYPE:
            //   C#:    double? StopLoss -> braucht ?? fuer Default
            //   Java:  Optional<Double> -> braucht .orElse(0.0)
            //
            // ?? = "Null-Coalescing Operator"
            //   C#:    position.StopLoss ?? 0
            //   Java:  Optional.ofNullable(stopLoss).orElse(0.0)
            double currentSl = position.StopLoss ?? 0;

            // ============================================================
            // SPIKE-SCHUTZ LOGIK (unveraendert seit v2)
            // ============================================================
            // Nur fuer Trades die BEREITS auf BE stehen (_beTriggered)
            //
            // ABLAUF:
            // 1. Normale Zeit: BE wird gesetzt (weiter unten)
            // 2. Spike-Zeit beginnt: SL auf Entry +/- 40 Pips
            // 3. Spike-Zeit endet: SL zurueck auf Entry -/+ 0.05 ATR
            if (_beTriggered.Contains(posId))
            {
                // PipSize = Groesse eines Pips in Preis-Einheiten
                // EURUSD: PipSize = 0.0001 (1 Pip = 0.0001)
                // USDJPY: PipSize = 0.01   (1 Pip = 0.01)
                //
                // 40 Pips * 0.0001 = 0.0040 fuer EURUSD
                // 40 Pips * 0.01   = 0.40   fuer USDJPY
                double spikeBuffer = SpikeBufferPips * symbol.PipSize;

                if (isSpikeTime)
                {
                    // ============================
                    // SPIKE-ZEIT AKTIV -> SL wegbewegen
                    // ============================
                    double spikeSl;

                    if (position.TradeType == TradeType.Buy)
                    {
                        // LONG: SL nach UNTEN verschieben (weg vom Preis)
                        // Entry 1.10000 - 40 Pips = 1.09600
                        spikeSl = entryPrice - spikeBuffer;

                        // Nur verschieben wenn aktueller SL NAEHER am Entry ist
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
                        // SHORT: SL nach OBEN verschieben (weg vom Preis)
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
                    return; // Waehrend Spike-Zeit KEINE normale BE-Logik
                }
                else if (_spikeProtected.Contains(posId))
                {
                    // ============================
                    // SPIKE-ZEIT VORBEI -> SL zurueck auf normales BE
                    // ============================
                    // NEU v3: BE-Level = Entry -/+ 0.05 ATR (statt Spread*1.5)
                    double dailyAtr = GetDailyAtr(position.SymbolName);
                    double beBuffer = dailyAtr > 0
                        ? BeBufferAtr * dailyAtr
                        : symbol.Spread * SpreadBufferMultiplier;  // Fallback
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
            // ============================================================

            // Kein neues BE setzen waehrend Spike-Zeit
            if (isSpikeTime)
                return;

            // NEU v3: Kein BE setzen ausserhalb der BE-Session
            // Default: BE nur zwischen 06:00-24:00 UTC
            // -> Asia (00:00-06:00) wird komplett uebersprungen
            if (!isBeSession)
                return;

            // BE wurde fuer diese Position schon gesetzt -> nichts zu tun
            if (_beTriggered.Contains(posId))
                return;

            // ========================================
            // SCHRITT 1: Daily ATR berechnen
            // ========================================
            double atr = GetDailyAtr(position.SymbolName);
            if (atr <= 0)
                return;

            // ========================================
            // SCHRITT 2: Werte vorbereiten
            // ========================================
            // Trigger-Distanz: 0.10 * ATR (unveraendert)
            double triggerDistance = BeTriggerAtr * atr;

            // NEU v3: Buffer = 0.05 * ATR (statt Spread * 1.5)
            // Beispiel EURUSD: ATR = 0.0060
            //   -> Trigger = 0.0006 (6 Pips Profit noetig)
            //   -> Buffer  = 0.0003 (SL 3 Pips unter Entry)
            double bufferDistance = BeBufferAtr * atr;

            // ========================================
            // SCHRITT 3: LONG oder SHORT?
            // ========================================
            if (position.TradeType == TradeType.Buy)
            {
                // ============================
                // LONG TRADE
                // ============================

                // NEU v3: BE-Level = Entry - 0.05*ATR (statt Entry - Spread*1.5)
                // Beispiel: Entry = 1.10000, ATR = 0.0060
                // -> BE-Level = 1.10000 - 0.0003 = 1.09970
                double beLevel = entryPrice - bufferDistance;

                // PRUEFEN: Wurde BE vielleicht schon manuell gesetzt?
                if (currentSl >= beLevel)
                {
                    _beTriggered.Add(posId);
                    return;
                }

                // TRIGGER PRUEFEN: Hat der Preis 0.10 ATR Profit erreicht?
                double triggerLevel = entryPrice + triggerDistance;

                // BID vs ASK:
                //   Bid = Preis zu dem du VERKAUFEN kannst (fuer LONG relevant)
                //   Ask = Preis zu dem du KAUFEN kannst (fuer SHORT relevant)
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
                // ============================
                // SHORT TRADE
                // ============================

                // BE-Level = Entry + 0.05*ATR (SL leicht ueber Entry)
                double beLevel = entryPrice + bufferDistance;

                if (currentSl != 0 && currentSl <= beLevel)
                {
                    _beTriggered.Add(posId);
                    return;
                }

                // TRIGGER PRUEFEN: Preis muss 0.10 ATR FALLEN
                double triggerLevel = entryPrice - triggerDistance;

                // Fuer SHORT: Ask pruefen (wir wuerden zum Ask zurueckkaufen)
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

        // ============================================================
        // NEU v3: GetDailyAtr() - Helper zum ATR berechnen
        // ============================================================
        // Ausgelagert weil ATR jetzt an 2 Stellen gebraucht wird:
        // 1. BE-Trigger Berechnung (Hauptlogik)
        // 2. Spike-Ende: SL zurueck auf BE-Level
        private double GetDailyAtr(string symbolName)
        {
            // MarketData.GetBars() = holt historische Kerzendaten vom Broker-Server
            // TimeFrame.Daily = Tageskerzen (D1)
            var dailyBars = MarketData.GetBars(TimeFrame.Daily, symbolName);
            if (dailyBars == null || dailyBars.Count < AtrPeriod + 1)
                return 0;
            return CalculateWildersAtr(dailyBars, AtrPeriod);
        }

        // ============================================================
        // CleanupClosedPositions() - Aufraeum-Methode
        // ============================================================
        // Entfernt IDs von Positionen die nicht mehr offen sind.
        // Ohne das wuerden die HashSets endlos wachsen.
        //
        // LAMBDA + RemoveWhere:
        //   C#:    _beTriggered.RemoveWhere(id => !openIds.Contains(id));
        //   Java:  beTriggered.removeIf(id -> !openIds.contains(id));
        //
        // "=>" in C# = "->" in Java (Lambda-Pfeil)
        // RemoveWhere = removeIf (entfernt alle Elemente wo die Bedingung true ist)
        private void CleanupClosedPositions()
        {
            var openIds = new HashSet<int>();
            foreach (var pos in Positions)
                openIds.Add(pos.Id);

            _beTriggered.RemoveWhere(id => !openIds.Contains(id));
            _spikeProtected.RemoveWhere(id => !openIds.Contains(id));
        }

        // ============================================================
        // ATR BERECHNUNG - Wilder's RMA (Running Moving Average)
        // ============================================================
        // Diese Methode berechnet den ATR EXAKT wie in unserem Python-Backtest.
        //
        // Wilder's RMA Formel:
        //   Erster Wert: Einfacher Durchschnitt der ersten N True Ranges
        //   Danach:      ATR_neu = (ATR_alt * (N-1) + TR_neu) / N
        //
        // Das ist die gleiche Berechnung wie:
        //   Python: df['atr'] = calculate_atr(df, 14)  (in indicators/base.py)
        private double CalculateWildersAtr(Bars bars, int period)
        {
            int count = bars.Count;  // .Count in C# = .size() in Java
            if (count < period + 1)
                return 0;

            // True Range Array berechnen
            double[] tr = new double[count];

            for (int i = 1; i < count; i++)
            {
                double high = bars.HighPrices[i];
                double low = bars.LowPrices[i];
                double prevClose = bars.ClosePrices[i - 1];

                // True Range = Maximum von:
                //   1. High - Low         (normale Tagesspanne)
                //   2. |High - PrevClose|  (Gap nach oben)
                //   3. |Low - PrevClose|   (Gap nach unten)
                tr[i] = Math.Max(high - low,
                         Math.Max(Math.Abs(high - prevClose),
                                  Math.Abs(low - prevClose)));
            }

            // PHASE 1: Erster ATR = SMA der ersten 'period' TRs
            double atr = 0;
            for (int i = 1; i <= period; i++)
                atr += tr[i];
            atr /= period;

            // PHASE 2: RMA-Glaettung
            // ATR_neu = (ATR_alt * (period - 1) + TR_neu) / period
            for (int i = period + 1; i < count; i++)
                atr = (atr * (period - 1) + tr[i]) / period;

            return atr;
        }

        // ============================================================
        // OnStop() - wird aufgerufen wenn Bot gestoppt wird
        // ============================================================
        protected override void OnStop()
        {
            Print("=== NNFX Breakeven Bot v3 gestoppt ===");
        }
    }
}

// ============================================================
// ZUSAMMENFASSUNG: C# vs Java Unterschiede in diesem Code
// ============================================================
//
// | Feature              | Java                          | C#                              |
// |----------------------|-------------------------------|--------------------------------|
// | Import               | import package.Class;         | using Namespace;                |
// | Package              | package name;                 | namespace name { }              |
// | Vererbung            | extends                       | :                               |
// | Annotation           | @Override                     | [Attribute] + override keyword  |
// | Properties           | getX() / setX() (7+ Zeilen)  | { get; set; } (1 Zeile)         |
// | String Format        | String.format("%s", x)        | $"{x}" (Interpolation)          |
// | Zahlen Format        | String.format("%.5f", x)      | $"{x:F5}"                       |
// | Null-Check           | x != null ? x : default       | x ?? default                    |
// | Nullable Types       | Optional<Double>              | double?                         |
// | String Vergleich     | .equals()                     | == (funktioniert korrekt!)      |
// | Methoden-Namen       | camelCase                     | PascalCase                      |
// | Private Felder       | camelCase                     | _camelCase (Unterstrich)        |
// | Listen-Groesse       | .size()                       | .Count                          |
// | foreach              | for (X x : list)              | foreach (var x in list)         |
// | Lambda               | id -> expression              | id => expression                |
// | removeIf             | set.removeIf(pred)            | set.RemoveWhere(pred)           |
// | HashSet Generics     | HashSet<Integer> (Wrapper)    | HashSet<int> (Primitiv OK!)     |
//
// VERSION HISTORY:
// | Version | Aenderungen                                                          |
// |---------|----------------------------------------------------------------------|
// | v1      | Basis-BE: SL auf Entry - Spread*1.5 bei 0.10 ATR Trigger            |
// | v2      | + Spike-Schutz: SL temporaer +/-40 Pips waehrend Rollover           |
// | v3      | + Session-Filter: BE nur 06-24 UTC (Asia Skip)                      |
// |         | + ATR-Buffer: SL auf Entry - 0.05*ATR statt Spread-basiert          |
// |         | + GetDailyAtr() als Helper ausgelagert                              |
