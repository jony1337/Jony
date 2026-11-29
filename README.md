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

## MetaTrader 5 (Windows)

1. Telepítsd a Pythont (3.10+, „Add Python to PATH” bepipálva) és az MT5 terminált a brókeredtől.
2. Az MT5-ben nyiss **demó számlát**, jelentkezz be, és kapcsold be az **Algo Trading** gombot.
3. Futtasd a `telepitsd.bat`-ot (egyszer), majd szerkeszd a `config.toml`-t: a `symbols` legyen
   pontosan az, ami a Piacfigyelőben látszik.
4. Indítás: `start_mt5.bat`. Leállítás: Ctrl+C, vagy hozz létre egy `STOP` nevű fájlt a mappában.

Backtest a brókered valódi adatain (a terminálnak futnia kell, bejelentkezve):
```bat
.venv\Scripts\python -m trader -c config.toml backtest --mt5 --bars 5000 --compare --save-csv adat
```
A `symbols` és `timeframe` a configból jön; `--compare` minden stratégiát lefuttat, `--save-csv` elmenti
az adatot, így később `--csv adat\EURUSD.csv` módon MT5 nélkül is újrafuttatható.

Stratégiakutatás (long + short, valódi spread + swap, tanuló/ellenőrző szakasz, nem köt):
```bat
.venv\Scripts\python -m trader -c config.toml backtest --mt5 --bars 100000 --save-csv adat\H1 --download-only
.venv\Scripts\python -m trader.research adat\H1
.venv\Scripts\python -m trader.research adat\M1 --scalp
```

Tudnivalók:
- A rendszer csak a saját, `magic` számmal jelölt pozícióihoz nyúl; a kézi kötéseidet nem zárja.
- A méretezés lotban történik (a bróker min. lotja és lépésköze szerint); ha a keret
  kisebb a minimális lotnál, nem köt.
- Éles számlán csak `TRADER_ALLOW_LIVE=yes` mellett indul (a számla típusát az MT5-től kérdezi le).
- Piacnyitás: akkor kereskedik, ha a figyelt szimbólumok jegyzése friss (az elmúlt 3 percben változott).
- CFD-nél a tőkeáttétet a bróker adja – a `max_position_pct` a névértékre vonatkozik, így
  a rendszer szándékosan nem használja ki a tőkeáttétet.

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
  broker/           sim (szimulált), alpaca (paper / éles), mt5 (MetaTrader 5)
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
