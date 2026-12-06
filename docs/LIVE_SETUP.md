# Live Python model: one-time setup (about 10 minutes)

The model runs on GitHub Actions every 20 minutes and writes to the Google Sheet. It needs one key:
a Google **service account** that is allowed to edit the Sheet.

## 1. Create the service account (Google Cloud, free)
1. Open https://console.cloud.google.com/ and sign in with the Google account that owns the Sheet.
2. Top bar → project picker → **New project** → name it `soccer-model` → Create (select it afterwards).
3. Search bar → **Google Sheets API** → **Enable**.
4. Search bar → **Service accounts** → **Create service account** → name `soccer-model-bot` → Create and continue → Done.
5. Click the new account → **Keys** tab → **Add key** → **Create new key** → **JSON** → Create. A `.json` file downloads.
6. Copy the account's email (looks like `soccer-model-bot@soccer-model-123.iam.gserviceaccount.com`).

## 2. Share the Sheet with it
Open the Sheet → **Share** → paste that email → **Editor** → untick "Notify" → Share.

## 3. Give the key to GitHub
1. Open https://github.com/kush0735/soccer-model/settings/secrets/actions → **New repository secret**.
2. Name: `GOOGLE_SERVICE_ACCOUNT_JSON`. Value: open the downloaded `.json` file in any text app, copy **all** of it, paste. Save.
3. Optional secrets (the run also reads these from the Sheet's Settings tab): `ODDS_API_KEY`, `API_FOOTBALL_KEY`.

## 4. Start it
GitHub → **Actions** tab → enable workflows if asked → **live model** → **Run workflow** → tick **Retrain the ML model now** → Run.
The first run takes ~10 minutes (downloads history and trains). After that it runs every 20 minutes by itself.

## What appears in the Sheet
New tabs starting with `PY ` (side by side with the Apps Script tabs until you are happy):
`PY Quick Board`, `PY Picks`, `PY Projections`, `PY Projections Results`, `PY Picks Results`, `PY Value Bets Results`,
`PY Injuries`, plus hidden logs. Status lines (`PY: ...`) are added at the bottom of the Settings tab.

To switch fully to Python later: set the repository variable `TAB_PREFIX` to `none` (we will do this together, after the Apps Script triggers are turned off).
