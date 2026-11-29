# Automata részvénykereskedő

Folyamatosan futó kereskedési rendszer. Ciklusonként (alapból percenként):

```
piaci adat → stratégia (jelzés) → kockázatkezelő (méretezés, limitek) → bróker (megbízás) → napló (SQLite)
```

Alapértelmezésben **szimulált módban** fut, valódi pénz és hálózat nélkül.

## Gyors kezdés

```bash
pip install -r requirements-dev.txt
python -m pytest                          # tesztek
python -m trader backtest                 # stratégia tesztje szintetikus adaton
python -m trader backtest --csv AAPL.csv  # ... vagy saját CSV-n (time,open,high,low,close,volume)
python -m trader run                      # folyamatos szimulált kereskedés (Ctrl+C a leállításhoz)
```

## Valós piac: Alpaca paper számla (ingyenes, amerikai részvények)

1. Regisztrálj: https://alpaca.markets → Paper Trading → API kulcs.
2. ```bash
   cp config.example.toml config.toml        # mode = "alpaca-paper"
   export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...
   python -m trader -c config.toml run
   ```
3. A rendszer a bróker órájából tudja, mikor van nyitva a tőzsde; zárva tartás alatt vár.

**Éles (valódi pénzes) mód** csak kettős megerősítéssel indul: `mode = "alpaca-live"` **és**
`TRADER_ALLOW_LIVE=yes`. Előtte hetekig futtasd paper módban.

## Biztonsági korlátok (`[risk]`)

| Beállítás | Jelentés |
|---|---|
| `max_position_pct` | egy pozíció max. mérete a tőke arányában |
| `max_open_positions` | egyszerre nyitott pozíciók max. száma |
| `max_daily_loss_pct` | ennyi napi veszteség után aznap nincs új vétel (kiszállás igen) |
| `stop_loss_pct` / `take_profit_pct` | pozíciónkénti automatikus zárás; stop után nincs azonnali visszavásárlás |
| `min_cash_reserve_pct` | mindig megtartott készpénz |
| `max_orders_per_day` | elszabadult ciklus elleni védelem |

További védelmek: csak long (nincs short, nincs tőkeáttét), **vészleállító fájl** (`touch STOP` → a
rendszer kilép), túl sok egymást követő hiba esetén leállás, minden megbízás naplózva a `trader.db`-ben.

## Folyamatos üzemeltetés

- **systemd:** `deploy/trader.service` (újraindul hiba után és gépindításkor).
- **Docker:** `docker build -t trader . && docker run -d --restart=always -v $PWD/data:/data --env-file .env trader`

## Felépítés

```
trader/
  engine.py         fő ciklus (Engine.step) + LiveRunner (végtelen ciklus, jelkezelés, hibatűrés)
  risk.py           kockázatkezelő – minden megbízás itt megy át
  strategies/       sma_cross (trendkövető), rsi_reversion (átlaghoz visszatérés)
  broker/           sim (szimulált), alpaca (paper / éles)
  data/             szintetikus, CSV, (Alpaca a broker/alpaca.py-ban)
  backtest.py       ugyanaz az Engine, múltbeli adaton; jelzés t-1 záróáron, teljesülés t nyitóáron
  journal.py        SQLite napló (orders, equity, events)
```

Új stratégia: `Strategy` leszármazott a `strategies/` alatt, `target()` visszaad `LONG`/`FLAT`/`HOLD`-ot,
majd regisztráld a `strategies/__init__.py` `REGISTRY`-ben.

## Fontos

A mellékelt stratégiák **példák, nem nyerő rendszerek** – a szintetikus backtestben a sima
buy & hold jóval nagyobb hozamot ad (a stratégia főleg a kisebb visszaesésben jobb). Egy stratégia múltbeli eredménye nem
garantálja a jövőbelit; élesítés előtt valós adaton végzett backtest és hosszabb paper futás kell.
