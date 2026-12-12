# NSE Supply / Demand scanner

Scans the ~2000 most liquid NSE stocks on **Daily, Weekly, Monthly and Quarterly** candles with the same rules as your
Pine indicator, and lists every stock that is **at a zone, near a zone, or has just formed a new zone**.
Runs free on GitHub, every weekday at 6:30 pm IST, and (optionally) sends changes to Telegram.

## Setup (browser only, nothing to install)

Menu names on GitHub change now and then. If something does not match, tell me what you see.

1. Create a new GitHub repository (public is simplest: unlimited free Actions minutes and free Pages).
2. Add these files at the top level of the repo: `scanner.py`, `test_scanner.py`, `requirements.txt`, `README.md`.
3. Create the file `.github/workflows/scan.yml` (type that full path as the file name in "Create new file") and paste the contents of `scan.yml`.
4. Repo Settings > Actions > General > Workflow permissions: choose **Read and write permissions**, save.
5. Open the **Actions** tab, pick "Supply Demand scan", **Run workflow**. The first full run can take 20-60 minutes.
6. Results appear in `results/latest.csv`. For the sortable web page, Settings > Pages > deploy from branch `main`, folder `/docs`.
   (Pages on a private repo needs a paid GitHub plan; the CSV and Telegram alerts work either way.)

## Check it matches TradingView first

Actions > Supply Demand scan > Run workflow, type `BAJAJCON` and timeframe `W`. The log lists every zone with date, range, score and
status. Compare with your weekly chart. If they differ, send me both and I will find the cause before you trust the scan.

## Telegram alerts (optional)

Create a bot with @BotFather, get the token, send your bot a message, then find your chat id.
Add repo secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (Settings > Secrets and variables > Actions).
The first run only seeds the history; after that you get only rows that are new since the previous run.

## What the columns mean

- **AT ZONE**: price is inside the zone. **NEAR**: within a set % of the zone edge (Daily 2, Weekly 4, Monthly 7, Quarterly 10). **FAR**: only shown when the zone is NEW.
- **NEW**: the zone formed on the most recent closed candle of that timeframe.
- **Fresh / Tested**: whether price has already come back into the zone since it formed.
- A weekly/monthly/quarterly candle counts as closed only after its last calendar day (month-end falling on a weekend appears on the next weekday run).

## Settings

All at the top of `scanner.py`: indicator parameters (`PARAMS`), per-timeframe EMA / near % (`TF`), `UNIVERSE_SIZE`, `MIN_PRICE`.
Quarterly uses a 20-bar trend EMA and 20-bar warm-up instead of 50 because most stocks do not have 12+ years of history.

## Limits you should know

- Data comes from Yahoo Finance (free, unofficial). Yahoo can throttle GitHub servers; the log prints how many symbols failed. Re-run if many did.
- The stock list is NSE's official list, ranked by 50-day median traded value; BSE-only stocks are not included.
- The page's win-rate boxes are an in-sample history check across the whole universe. They show whether the rules ever worked; they do not predict anything.
