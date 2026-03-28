# NNFX Bots - Installation in cTrader

## Uebersicht

Zwei separate Bots:
1. **NNFXTradingBot.cs** (v2) - Entry/Exit Logik, laeuft pro Symbol (23 Instanzen)
2. **BreakevenBot.cs** (v3) - BE-Regel, laeuft einmal fuer alle Paare

### NNFXTradingBot v2 - Aenderungen
- Kein virtuelles Trailing mehr nach TP
- Nach TP: Paar wird einfach blockiert bis naechster ALMA Cross
- News-Filter: Kein Entry am Tag von Zinsentscheidungen/NFP (manuell beachten oder extern implementieren)
- HINWEIS: News-Filter ist im Bot noch NICHT automatisch implementiert (kein Kalender-Zugriff in cTrader). Manuell beachten oder separaten News-Bot bauen.

---

# NNFX Breakeven Bot - Installation in cTrader

## Was macht der Bot?
- Scannt jede Sekunde alle offenen Positionen
- Wenn Preis >= Entry + 0.10 × ATR(14) → SL auf Entry - (Spread × 1.5)
- Funktioniert fuer LONG und SHORT
- Einmalig pro Trade (bewegt SL nur in Gewinnrichtung)

## Installation Schritt fuer Schritt

### 1. cTrader oeffnen
- Starte cTrader (IC Markets Demo)

### 2. Algo-Bereich oeffnen
- Links unten auf das **Roboter-Symbol** klicken (oder Menueleiste: "Algo")
- Oder: Klick auf "Automate" Tab unten

### 3. Neuen cBot erstellen
- Im Algo-Panel: Rechtsklick auf **"cBots"** → **"New cBot"**
- Name: `BreakevenBot`
- Es oeffnet sich der Code-Editor

### 4. Code einfuegen
- Den gesamten vorhandenen Code LOESCHEN
- Den Inhalt von `BreakevenBot.cs` EINFUEGEN (komplett kopieren)

### 5. Kompilieren
- Klick auf **"Build"** (oder Ctrl+B)
- Unten im Log sollte stehen: **"Build succeeded"**
- Falls Fehler: Screenshot machen und mir zeigen

### 6. Bot starten
- Im Algo-Panel: Doppelklick auf **"BreakevenBot"** unter cBots
- Oder: Rechtsklick → "Add Instance"
- Ein beliebiges Chart waehlen (z.B. EURUSD) - der Bot ueberwacht ALLE Paare
- Parameter pruefen:
  - ATR Period: **14**
  - BE Trigger (ATR): **0.10**
  - Spread Buffer Multiplier: **1.5**
  - Label Filter: **leer lassen** (ueberwacht alle Trades)
- Klick auf **"Start"** (Play-Button)

### 7. Pruefen ob er laeuft
- Unten im Log-Tab sollte stehen:
  ```
  === NNFX Breakeven Bot gestartet ===
  ATR Period: 14
  BE Trigger: 0.10 ATR
  Spread Buffer: 1.5x Spread
  Label Filter: ALLE Positionen
  ```
- Wenn ein Trade den BE-Trigger erreicht, erscheint:
  ```
  [BE] EURUSD LONG: SL -> 1.10005 (Entry=1.10010, ATR=0.00800, Buffer=0.00005)
  ```

## Testen auf Demo

1. Oeffne manuell einen Trade (z.B. EURUSD LONG, 0.01 Lots)
2. Setze SL auf 1.5 ATR unter Entry
3. Warte bis der Preis 0.10 ATR in deine Richtung laeuft
4. Der Bot sollte automatisch den SL verschieben
5. Pruefe im Log ob die Meldung erscheint

## Wichtige Hinweise

- Der Bot muss nur auf **EINEM** Chart laufen - er ueberwacht automatisch alle offenen Positionen
- Der Bot laeuft auf **cTrader Cloud** - dein PC muss NICHT an sein
  - Dafuer: Rechtsklick auf Bot-Instanz → "Run on Cloud"
- Wenn du den Bot stoppst, bleiben alle SLs wo sie sind
- Der Bot aendert KEINE Take-Profits, nur Stop-Losses
- Der Bot oeffnet KEINE neuen Trades
