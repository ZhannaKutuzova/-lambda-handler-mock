# 🧪 Lambda Handler Mock

This repository contains two small utilities:

1. **Lambda handler demo** – a minimal `lambda_function.py` showcasing how an
   AWS Lambda handler might process and echo input events.
2. **ExpectedScore Premier League pipeline** – a CLI utility that logs into
   [expectedscore.com](https://expectedscore.com), extracts standings and match
   data for multiple seasons, engineers features, trains predictive models, and
   exports structured datasets.

## 🚀 How to Run Locally

Run the Lambda mock:

```bash
python3 lambda_function.py
```

Run the ExpectedScore pipeline:

```bash
# supply credentials via CLI or environment variables
python3 expectedscore_scraper.py \
  --username "$EXPECTED_SCORE_USERNAME" \
  --password "$EXPECTED_SCORE_PASSWORD"
```

If you already have a valid Netscape cookie jar (`cookies.txt`), the script will
reuse it automatically. A cookie export named `expectedscore.com_cookies.txt`
will also be detected, so you can drop the Playwright/Chrome capture straight
next to the script without renaming it. Alternatively, supply an existing
`PHPSESSID` via `--session-cookie` (or the `EXPECTED_SCORE_SESSION_COOKIE`
environment variable) and the scraper will apply it, verify access, and persist
the cookie for subsequent runs. When credentials are supplied the session is
established via direct `requests` calls, refreshed cookies are stored to
`cookies.txt`, and subsequent runs can omit the credentials.

### Dependencies

Install the required Python stack (`pandas`, `beautifulsoup4`, `requests`,
`numpy`, `scikit-learn`) before running the pipeline:

```bash
pip install -r requirements.txt
```

> ℹ️  If `numpy`/`scikit-learn` are not available the CLI still runs, collects the
> CSV exports, and simply skips the modelling stage while emitting a warning.

## 📦 Outputs

Running the scraper produces several artefacts under `expectedscore_epl/`:

- `standings.csv` – per-season standings across metrics (`xG`, `xG90`, `last 5`,
  `0.3 max`, `Power rank`, `0.3 power`) and scopes (`All games`, `Home`,
  `Away`).
- `matches.csv` – historical and upcoming fixtures with scores, xG values,
  kick-off times, and canonical match URLs.
- `features_sample.csv` – a 10-row sample of the engineered feature matrix used
  for modelling.
- `model_report.json` – accuracy/log-loss/F1 metrics for both a logistic
  regression baseline and a calibrated random forest, plus feature importances.
- `predictions_upcoming.csv` – probability forecasts for the next 30 upcoming
  matches, including an implied edge metric.

Each run prints dataset sizes and previews so you can quickly inspect the
resulting tables.
