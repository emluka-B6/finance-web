# Shared research dependency

For a reproducible install, run `python -m pip install -r requirements-research.txt`
from the repository root. The file pins the shared library to a Git commit.

For local development, clone `llm_research` next to your `emluka-B6/finance-web`
checkout. From the root of the finance-web checkout, install the sibling
checkout in the same Python environment you use to run the app and its CLI tools:

```sh
python -m pip install -e ../llm_research
```

Use the app's interpreter explicitly if another environment is active (for
example, `venv/bin/python -m pip install -e ../llm_research`). Verify the import
with that same interpreter:

```sh
venv/bin/python -c 'from llm_research import search_runner; print(search_runner.__file__)'
```

An editable install imports from the sibling checkout rather than copying its
source into `site-packages`. Restart the app after changing the installation.
Do not install the pinned requirements over the editable install: the pin is a
separate deployment option and must be updated to a published commit containing
the shared search runner and tracing changes before deploying this app revision.

To opt into LangChain chat, install `python -m pip install -e '../llm_research[langchain]'`
from the repository root and set `LLM_CHAT_BACKEND=langchain`. This supports
OpenAI, DeepSeek, and Z.ai GLM. GLM uses the OpenAI-compatible chat endpoint;
model-driven external search requires a model that supports function tools.
This applies to plain chat and model-driven external search (including Tavily
and Parallel). Native search keeps its existing provider-specific path. Unset
the variable to return to the existing SDK/HTTP selection.

# Finance Web

A Flask-based finance dashboard for viewing market news, stock tables, interactive OHLC charts, and a session-backed list of favourite tickers. The application obtains market data and news from Yahoo Finance.

> **Disclaimer:** This project is for informational and educational use only. Market data may be delayed, incomplete, or unavailable; it is not investment advice.

## Features

- Yahoo Finance news feeds, including general and company-specific headlines
- Searchable ticker lookup and session-backed favourites
- Interactive Chart.js and Lightweight Charts views with selectable OHLC intervals
- On-demand historical OHLC data for chart navigation
- Snapshot tables for the WIG20 and the "Magnificent Seven" stocks
- User registration, login, roles, and an administrator-only user-management page
- Activity logging for authenticated users
- SQLite-backed application data and development sessions; Redis support for production sessions

## Technology

- Python and Flask
- Flask-SQLAlchemy, Flask-Migrate, Flask-Login, and Flask-Session
- SQLite for local development
- `yfinance`, pandas, and Yahoo Finance RSS/search endpoints for market data
- Chart.js and Lightweight Charts for browser-side charting

## UI theme

All application styling lives in `server/static/css/theme.css`. The design tokens at the top of that file (brand blue primary, orange secondary, semantic colours, corner radii, shadows and spacing) drive the whole interface. Change a token there to re-theme every view at once.

- Primary blue is used for selected/active states, links and primary actions.
- Orange is the supporting brand accent (page-title rule, panel accents, secondary call to action and highlights).
- Cards, panels, dropdowns, inputs, buttons and table frames are rounded via the `--app-radius-*` tokens.
- Charts read the same palette through `server/static/js/theme.js`, which resolves `--app-chart-*` CSS variables for Chart.js and Lightweight Charts.

## Prerequisites

- Python 3.10 or newer
- Internet access to retrieve Yahoo Finance market data and news feeds

## Local setup

This repository does not currently include a dependency manifest. Create and activate a virtual environment, then install the packages imported by the application:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install Flask Flask-Login Flask-Migrate Flask-Session Flask-SQLAlchemy \
  email-validator feedparser pandas pytz yfinance pytest
```

Set a secret key before running the application. Generate a suitably random value for any non-local environment:

```bash
export SECRET_KEY="replace-with-a-long-random-secret"
```

## Run the application

From the repository root, start Flask as a module:

```bash
source .venv/bin/activate
FLASK_ENV=development python -m server.app
```

The development server listens at <http://127.0.0.1:5000>. On first launch, the application creates its SQLite tables automatically. Register an account at <http://127.0.0.1:5000/register>, then sign in at <http://127.0.0.1:5000/login>.

## Updating an existing installation

AI preferences saved at `/settings` are shared by all users and restored at
startup from `llm_preferences.json` in Flask's instance directory. No database
migration is needed for these preferences. An API key entered in the form is
stored in plaintext in this owner-only file; keep it out of source control and
protect any backups. If you use a key from `.env`, leave the form field blank
to avoid copying that key into the preferences file. A blank field also keeps
any key previously entered through the form.

Pulling new application code does **not** apply database migrations automatically. Before starting a version that includes a new migration, stop the application and back up the database. For the default SQLite configuration, the database file is `server/instance/sqlite_alchemy.db`:

```bash
cp server/instance/sqlite_alchemy.db server/instance/sqlite_alchemy.db.backup
```

Apply all pending migrations from the `server` directory:

```bash
cd server
source ../venv/bin/activate
PYTHONPATH=".." flask --app app db upgrade
```

To confirm the installed migration version without changing the database, run:

```bash
PYTHONPATH=".." flask --app app db current
```

### Favourites upgrade

The user-scoped favourites update adds a `favorite` table. Existing user accounts and their other database data are preserved. Favourites created by the old version were stored only in the browser session under one shared key, with no owner information, so they cannot be safely assigned to a particular user during migration. After upgrading, each user should sign in and add their own favourites again. Any old shared session value is discarded on the next login or logout to prevent it being shown to another user.

## Testing an older revision safely

Use the worktree helper to test another revision without changing the current checkout or its development database. The tool creates a sibling worktree and makes an isolated, SQLite-consistent copy of `server/instance/sqlite_alchemy.db`; database migrations and destructive tests can then be run safely in that copy.

From the repository root:

```bash
python tools/create_test_worktree.py <revision> <worktree-name>
```

For example, to test the previous commit:

```bash
python tools/create_test_worktree.py HEAD~1 finance-web-previous
cd ../finance-web-previous
```

When finished, return to the original repository root and remove the worktree and its copied database:

```bash
python tools/remove_test_worktree.py finance-web-previous
```

The creation tool refuses to overwrite an existing directory. Add `--no-database-copy` when a database copy is not needed. The removal tool refuses to delete a dirty worktree; use `python tools/remove_test_worktree.py --force finance-web-previous` only when its uncommitted changes can be discarded. Run either tool with `--help` for all options.

## Main routes

| Route | Description |
| --- | --- |
| `/news` | General and ticker-specific Yahoo Finance news dashboard |
| `/chartjs/<symbol>` | OHLC chart rendered with Chart.js, for example `/chartjs/AAPL` |
| `/lightweight/<symbol>` | OHLC chart rendered with Lightweight Charts |
| `/wig20` | WIG20 market table |
| `/mag7` | Magnificent Seven market table |
| `/register`, `/login`, `/logout` | Account registration and authentication |
| `/activity` | Authenticated user activity statistics |
| `/` | Administrator-only user-management page |

The chart and favourites interfaces also use JSON endpoints such as `/get_ohlc`, `/get_ohlc_range`, `/search_ticker`, `/get_favorites`, and `/toggle_favorite/<symbol>`.

## Configuration

| Variable | Development behavior | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | Falls back to `dev_secret_key` if unset | Signs Flask sessions and flash messages. Always set a strong value outside local development. |
| `FLASK_ENV` | Defaults to `development` | Selects the session backend. Development uses a SQLite-backed session store. |
| `REDIS_URL` | Not required in development | When `FLASK_ENV=production`, enables Redis-backed server-side sessions. Example: `redis://localhost:6379/0`. |
| `LLM_API_KEY` | Empty (falls back to the hardcoded WIG20 list) | API key for the LLM used to look up the current WIG20 constituents. |
| `LLM_PROVIDER` | `openai` | Provider key selecting the OpenAI-compatible base URL: `openai` (`https://api.openai.com/v1`), `deepseek` (`https://api.deepseek.com/v1`), or `zai` (`https://api.z.ai/api/paas/v4`). Can also be changed on the Settings page, which overrides this default. |
| `LLM_MODEL` | First model of the selected provider | Model name for the LLM call (e.g. `gpt-4o`, `deepseek-v4-pro`, `glm-5.3`). Can also be changed on the Settings page. |
| `LLM_USE_WEB_SEARCH` | `1` | When enabled, the WIG20 lookup uses web search first. Set to `0` to skip it and go straight to the plain chat call. |
| `LLM_WEB_PROVIDER` | `native` | Web-search provider, also selectable on the Settings page. `native` uses OpenAI's own Responses API web-search tool and is only valid with the `openai` LLM provider (DeepSeek and Z.ai have no native tool; the Settings page disables the option and the server rejects the pair). `tavily`, `parallel` and `glm` are external providers the model calls itself through the shared tool-call driver, using the provider's SDK, so they work with any LLM provider. |
| `LLM_MAX_SEARCHES` | `1` | Search budget for the external providers (tool-call mode): how many times the model may search before it must answer. Also selectable on the Settings page, which accepts 1-10. |
| `WIG20_DIAGNOSTICS_LOG` | `cache/wig20_diagnostics.jsonl` | Append-only log file (pretty-printed JSON, one record per lookup) where each lookup's status (`requested_at` request timestamp, model, source, cited/visited URLs, JSON errors, repeated tickers, count, format issues) is stored for later statistics. `visited_urls` holds the search sources after de-duplication by hostname and removal of clearly irrelevant domains; `cited_urls` holds only the URLs actually cited in the final answer. |
| `WIG20_REFRESH_PERIOD` | `1D` | `1D` daily, `1W` weekly, or `1M` monthly. |
| `WIG20_REFRESH_TIME` | `00:00` | Server-local time in 24-hour `HH:MM` format (`00:00`–`23:59`). |
| `WIG20_REFRESH_WEEKDAY` | `monday` | Full English weekday name; used only with `1W`. |
| `WIG20_REFRESH_MONTH_DAY` | `1` | Day `1`–`31`; used only with `1M`. If the day does not exist, run on the last day of that month. |
| `WIG20_REFRESH_ON_START` | `0` | Set to `1`/`true` to force an immediate refresh on startup. Even with `0`, startup refreshes if the cache is missing or predates the most recent scheduled run. |

For example, set `WIG20_REFRESH_PERIOD=1W`, `WIG20_REFRESH_WEEKDAY=friday`,
and `WIG20_REFRESH_TIME=18:00` in `.env` to refresh every Friday at 18:00.
Restart the app after changing the schedule. Times use the app process's local
timezone, not the browser's. Invalid active settings are rejected at scheduler startup.

### Global Equity Market Drivers

for the latest successful AI research. Use **Saved analysis** to view up to
50 saved successful reports. The 50 most recent Sentiment executions
appear alongside WIG 20 searches in the admin-only AI Diagnostics page.
Research uses the configured LLM and
web search (`LLM_USE_WEB_SEARCH=1`); opening the page does not run research.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `MARKET_SENTIMENT_REFRESH_PERIOD` | `1D` | `1D`, `1W`, or `1M`, independent of WIG20. |
| `MARKET_SENTIMENT_REFRESH_TIME` | `00:00` | Server-local `HH:MM`. |
| `MARKET_SENTIMENT_REFRESH_WEEKDAY` | `monday` | Full English weekday, used for `1W`. |
| `MARKET_SENTIMENT_REFRESH_MONTH_DAY` | `1` | Day `1`–`31`, used for `1M`; falls back to the last day in shorter months. |
| `MARKET_SENTIMENT_REFRESH_ON_START` | `0` | Force a run on every startup when enabled. Otherwise, startup runs if there is no cached report, the latest attempt failed, or the latest successful attempt predates the most recent scheduled slot. |
| `MARKET_SENTIMENT_MAX_POSITIVE` | `5` | Maximum upside factors, `0`–`5`. |
| `MARKET_SENTIMENT_MAX_NEGATIVE` | `5` | Maximum downside factors, `0`–`5`. |
| `MARKET_SENTIMENT_MIN_POSITIVE` | `2` | Upside research target, `0` through the configured maximum. |
| `MARKET_SENTIMENT_MIN_NEGATIVE` | `2` | Downside research target, `0` through the configured maximum. |
| `MARKET_SENTIMENT_PREFERRED_DOMAINS` | unset | Optional comma-separated hostnames to prefer during market-driver web search, without excluding other reliable sources. Example: `reuters.com,bloomberg.com,federalreserve.gov,ecb.europa.eu`. |

Unset minimums are capped at their corresponding maximum. Reports can fall short
when there is not enough verified evidence; diagnostics record the shortfall.
Market sentiment searches using Parallel apply a publication-date lower bound
from the report window and request live freshness. The report still checks event dates separately.
| `MARKET_SENTIMENT_LOOKBACK_DAYS` | `3` | Calendar days including today, `1`–`3`. |
| `MARKET_SENTIMENT_CACHE_FILE` | `cache/market_sentiment.json` | Last successful result and recent execution history. |

Restart after changing these settings. Like WIG20, the scheduler starts under
`python -m server.app`; importing the app alone does not start it.

Application data is stored in SQLite. Local database, cache, and session files are intentionally ignored by Git.

## Tests

Run the complete test suite from the repository root:

```bash
source .venv/bin/activate
pytest
```

Flask application and integration tests are located in `server/tests`. Unit tests for the shared LLM and web-search tools are maintained in the `llm_research` repository. The suites use pytest fixtures and mocks to avoid relying on live external services where applicable.

`server/tests/test_navbar_hover_css.py` does not need a browser: it checks the CSS invariants that keep the hover-opened navbar dropdowns usable (the transparent bridge over the gap between a nav link and its menu, and the `:not(.show)` scope that leaves click/keyboard menus to Bootstrap). Update or extend it whenever the desktop dropdown CSS changes.

## Project layout

```text
finance-web/
├── server/
│   ├── app.py              # Flask application factory and configuration
│   ├── chart.py            # Chart pages and OHLC endpoints
│   ├── favs.py             # Ticker search and favourites endpoints
│   ├── news.py             # Yahoo Finance RSS news dashboard
│   ├── table.py            # WIG20 and Magnificent Seven tables
│   ├── user.py             # Authentication and user management
│   ├── templates/          # Jinja templates
│   └── tests/              # Pytest suite
├── tools/                  # Standalone web-search/LLM scripts + shared modules
│   └── tests/              # Pytest suite for tools/
├── misc/                   # SQLAlchemy models and extension setup
└── pytest.ini              # Pytest configuration
```

## Data-source note

Yahoo Finance endpoints and the `yfinance` library are third-party services. Their availability, returned symbols, rate limits, and data quality are outside this project’s control. Avoid making rapid repeated requests, and add appropriate caching, error handling, and provider-compliance checks before deploying this application for real users.

## Security note

The built-in Flask server runs with debug mode enabled and is appropriate only for local development. Before a production deployment, use a production WSGI server, configure Redis and a strong `SECRET_KEY`, disable debug mode, manage database migrations, and review authentication, authorization, rate limiting, and external-service failure handling.
