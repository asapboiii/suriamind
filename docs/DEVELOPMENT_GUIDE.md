# Development Guide — build SuriaMind step by step

Each step says **what you do**, **which files are involved**, and **how to know it worked**.
Follow them in order. Steps 1–3 take ~20 minutes; Step 3b lets you see the whole system
working on demo data before you touch any real dataset.

> **Mapping to your Chapter 3 methodology**
>
> | Methodology phase | Guide step | Code |
> |---|---|---|
> | Data Collection | 4 | `data/download.py`, `scripts/01_*` |
> | Data Preprocessing | 5 | `data/preprocess.py`, `scripts/02_*` |
> | Model Development | 6, 7 | `models/`, `vision/`, `scripts/03_*`, `04_*` |
> | System Integration | 9, 10 | `agent/`, `api/`, `alerts/`, `scripts/06_*`, `07_*` |
> | Testing & Evaluation | 8, 11, 13 | `evaluation/`, `simulation/`, `tests/`, `scripts/05_*`, `08_*` |

---

## Step 1 — Set up the project

You need Python **3.10 or newer** and VS Code (or any editor).

```bash
cd suriamind
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt    # large: includes PyTorch via ultralytics
pip install -e .                   # makes `import suriamind` work from anywhere
cp .env.example .env               # Windows: copy .env.example .env
```

`pip install -e .` ("editable install") is what lets every script do
`from suriamind.models import forecasting` without any `sys.path` tricks.

**It worked if:** `python -c "import suriamind; print(suriamind.__version__)"` prints `3.6.0`.

## Step 2 — Understand the layout (5 minutes)

Read the tree in the README, then remember three rules:

1. **`src/suriamind/` = logic.** Each folder is one capability (data, models, vision, agent…).
2. **`scripts/` = buttons.** Numbered `00`–`10`, each calls into `src/`. No logic inside.
3. **`config.py` is the only file that reads `.env` or knows folder paths.** If you need a
   new setting, add it there (and to `.env.example`).

How data flows:

```
Kaggle + NASA ─► preprocess ─► merged_hourly.csv ─┬─► Prophet ──────► forecast  ┐
                                                  └─► Isolation Forest ► anomaly ├─► tools ─► LangGraph agent ─► Telegram
Panel photos ───► split train/val ─► YOLOv8 ─────────────────► fault diagnosis  ┘            (DeepSeek V3)       + dashboard
Open-Meteo (live) ──────────────────────────────────────────► weather           ┘
```

## Step 3 — Check your environment

```bash
python scripts/00_check_env.py
```

✓/✗ for every package, your `.env` keys, data files and trained models. Early on many
data/model lines will be ✗ — that only means "not done yet". Any ✗ under **Packages**
means `pip install -r requirements.txt` didn't finish.

## Step 3b — (Optional, recommended) See it all work on demo data

```bash
python scripts/make_demo_data.py     # synthetic hourly data + toy images
python scripts/03_train_models.py    # trains Prophet + Isolation Forest (~1 min)
python scripts/05_evaluate.py        # metrics + 6 scenario tests
python scripts/07_run_api.py         # open http://localhost:8000: create the account (first visit), then sign in
```

> ⚠ **Demo data is synthetic.** Use it to learn the workflow and to debug. **Never put
> numbers from demo data in your report.** Delete `data/processed/merged_hourly.csv`
> before Step 5 so you can't confuse the two.

## Step 4 — Collect the real data (Phase: Data Collection)

**4a. Kaggle solar generation** (manual — needs a free Kaggle login)
Download *Solar Power Generation Data* by **Ani Kannal**
(`kaggle.com/datasets/anikannal/solar-power-generation-data`) and place
`Plant_1_Generation_Data.csv` in `data/raw/`.

**4b. NASA POWER weather** — the dates **must match the Kaggle file**
(it covers 15 May – 17 Jun 2020), otherwise the merge in Step 5 is empty:

```bash
python scripts/01_download_data.py nasa --start 20200515 --end 20200617
```

**4c. Electricity consumption (data.gov.my)**

```bash
python scripts/01_download_data.py consumption
```

If it fails, the script says so and **does not invent data** — download the file from the
data.gov.my catalogue and save it as `data/raw/tnb_domestic.csv`. (Check the URL in
`data/download.py` if the portal has renamed the file.)

**4d. Panel fault images** (manual, Kaggle). Create one folder per class:

```
data/raw/panel_images/
    clean/  dust/  bird_droppings/  physical_damage/  shading/
```

Put each image in the folder matching its label. Record the dataset's **uploader name and
URL** for your references.

**4e. Live weather** (Open-Meteo) needs no download — the agent fetches it at run time.
`python scripts/01_download_data.py weather` just saves a snapshot to `data/live/`.

> **Honest limitation to state in your thesis:** the Kaggle plant is in India (2020), while
> the weather is for Shah Alam. The pipeline is location-parametrised (`LATITUDE`,
> `LONGITUDE` in `.env`), and the simulated single household is scaled from the plant's
> output — so this demonstrates the *method*, not a Shah Alam field measurement. An examiner
> may ask; have this answer ready.

## Step 5 — Preprocess (Phase: Data Preprocessing)

```bash
python scripts/02_preprocess.py all
```

What `data/preprocess.py` does:

| Operation | Function | Detail |
|---|---|---|
| **Clean** | `clean_weather` | NASA's `-999` → missing → linear interpolation |
| **Merge** | `merge_generation_weather` | inner join on timestamp; errors clearly if dates don't overlap |
| **Scale** | `load_kaggle_generation` | plant output → one 5 kWp household (the "simulated single household") |
| **Label/Split (tabular)** | `chronological_split` | 80 % train / 20 % test **in time order** (shuffling would leak the future) |
| **Label/Split (images)** | `split_image_dataset` | class folders → `train/` + `val/` for YOLOv8 |

**Output:** `data/processed/merged_hourly.csv` and `artifacts/results/dataset_summary.json`.
**Copy the row counts from that summary into your proposal/Chapter 3 — it is your sample size.**

## Step 6 — Train forecasting + anomaly models (Phase: Model Development)

```bash
python scripts/03_train_models.py
```

- `models/forecasting.py` → **Prophet** with two weather inputs, **sunlight (irradiance)**
  and **temperature**, trained on the first 80 %, evaluated on the last 20 % with **MAE**
  and **RMSE**. It also computes a "same hour yesterday" baseline so you can show Prophet
  beats a naive method. Design choices you can defend in your viva:
  - *Why only two inputs?* Humidity, rain and cloud all rise and fall with the time of
    day, just like sunlight (multicollinearity). With all five inputs, testing showed the
    model learning huge cancelling coefficients and forecasting 27 kW for a 5 kW system on
    new weather. Their effect already shows in the measured sunlight. Coefficients are also
    regularised (`REGRESSOR_PRIOR_SCALE = 0.5`).
  - *Why a flat trend?* A month of solar data has no long-term trend; a linear trend learned
    on 2020 data would drift when forecasting in later years.
  - Output is forced to 0 kW when there is no sunlight.
- `models/anomaly.py` → **Isolation Forest** (unsupervised) on sunlight, temperature,
  humidity, output and one engineered feature, `perf_ratio` (actual output ÷ output expected
  from sunlight), the standard PV health indicator. Without it, recall was ~10 % in testing;
  with it, 90–100 %. `cloud_factor` is not used: in training it comes from NASA clear-sky
  data, but live it would be Open-Meteo cloud cover, a different quantity with the same name.
- **Retrain after updating the code.** A model saved by an older version is detected and
  ignored (the system falls back to the physics estimate / simple rule and logs
  "run scripts/03_train_models.py again").
- Real data has **no fault labels**, so the script **injects** known faults (40–80 % output
  loss) into the held-out 20 % to compute precision / recall / F1. **State this in your
  thesis** — it is a legitimate method, but must be disclosed.

**Output:** `artifacts/models/prophet_model.json`, `anomaly_model.joblib`,
`artifacts/results/metrics_models.json`.

## Step 7 — Train the YOLOv8 vision model

```bash
python scripts/04_train_vision.py --epochs 30
```

- Needs Step 5's image split. The first run downloads the small pretrained `yolov8n-cls.pt`.
- **No GPU?** It still runs on CPU, just slower. Google Colab's free GPU is a good option:
  upload the `data/processed/panel_images` folder, run the same command, then download
  `artifacts/models/panel_fault.pt` into your local `artifacts/models/`.
- Before this model exists, `vision/predict.py` uses a simple brightness/colour heuristic
  and labels the result `method: "heuristic"` so it can never be mistaken for YOLOv8.

**Where the fault is on the photo (`vision/locate.py`).** YOLOv8n-cls is a *classifier*: it
names the fault for the whole photo but gives no boxes. Every result therefore also carries
`regions` (boxes as fractions of the photo) and `region_method`:

| `region_method` | When | How the boxes are found |
|---|---|---|
| `spots` | Bird droppings | Image processing (OpenCV): remove the bright grid lines and frames, keep small bright, low-colour blobs that sit on dark cells, join the pieces of each splash. One box per dropping. |
| `attention` | Other faults (YOLOv8 only), or droppings when no spot is found | Occlusion sensitivity (Zeiler & Fergus, 2014): grey out each square of a 6×6 grid and see how much the model's score drops. The squares that matter most are boxed. |
| `none` | Clean panel, or nothing stands out | The label covers the whole photo. |

The dashboard draws a numbered, labelled box on each region, and the Telegram alert sends the
same marked photo. To get exact boxes for *every* fault type you would need a YOLOv8
**detection** model trained on photos with hand-drawn boxes (for example with Roboflow or
Label Studio). That is listed as future work.

**Refusing photos that aren't solar panels (`vision/panel_check.py`).** The model only knows
panel classes, so a photo of anything else still gets one of them (a rubbish pile came out as
"bird droppings 57%"). Before showing a result, SuriaMind checks:

| Check | How |
|---|---|
| Looks like a panel | OpenCV: at least 15 long straight lines, mostly in two directions (cell grid and frames), and not a very colourful scene without a clear grid (colourfulness, Hasler & Süsstrunk 2003) |
| Model is sure | YOLOv8 confidence of at least `PANEL_MIN_CONFIDENCE` (default 50%) |

A photo is refused if either check fails. The model's confidence alone isn't enough:
classifiers are often very sure about photos unlike their training data (a small test model
gave 100% "bird droppings" to a photo of a horse). Refused photos get a 422 *"This doesn't look like a solar panel"* and are not saved,
logged or sent to Telegram. `PANEL_CHECK=false` in `.env` turns the check off.

**The stronger fix:** add a `not_panel` class. Put 100–300 everyday photos (people, roofs,
cars, rubbish, plants, rooms) in `data/raw/panel_images/not_panel/`, run Step 5 and Step 7
again, and the model learns to say "not a panel" itself. SuriaMind obeys that class directly.

Step 8 prints how many of your **real** panel test photos the check would refuse. It should
be 0 or close to it; if not, lower `PANEL_MIN_CONFIDENCE` or tell your supervisor why.

## Step 8 — Evaluate (Phase: Testing & Evaluation)

```bash
python scripts/05_evaluate.py
```

Writes `artifacts/results/metrics.json` and prints the results below. They are for your
report (Chapter 4); the dashboard doesn't show them.


| Component | Metrics |
|---|---|
| Forecasting | MAE, RMSE (+ naive baseline) |
| Anomaly detection | precision, recall, F1 |
| Vision | accuracy, **confusion matrix** (⚠ only meaningful after Step 7) |
| Decision logic | 6 simulated homeowner scenarios, pass/fail table |

These tables are your Chapter 4 results. The scenarios live in
`evaluation/scenarios.py` — add your own supervisor-approved cases there.

## Step 9 — Run the agent (Phase: System Integration)

**9a. Get a DeepSeek API key** (platform.deepseek.com) → put it in `.env` as
`DEEPSEEK_API_KEY`.

**9b. Telegram (optional but part of your scope):**
1. Telegram → **@BotFather** → `/newbot` → copy the token → `TELEGRAM_BOT_TOKEN`
2. Telegram → **@userinfobot** → `/start` → copy your id → `TELEGRAM_CHAT_ID`
3. Send your new bot any message once (bots can't message you first).

Without these, alerts are **logged instead of sent**, so nothing breaks.

**9c. Run it**

```bash
python scripts/06_run_agent.py                 # one cycle
python scripts/06_run_agent.py --loop          # every 5 minutes, hands-free
python scripts/06_run_agent.py --image path/to/panel.jpg
```

How the agent works (read `agent/graph.py` — it is ~40 lines):

```
START → agent (DeepSeek) ──tool calls?──► tools ─┐
           ▲                                       │   ← the ReAct loop
           └───────────────────────────────────────┘
           └─ no tool calls ─► END
```

The 6 tools are one file each in `agent/tools/`: weather, forecast, anomaly, vision,
optimise, alert. **To add a capability: add a file there and list it in
`agent/tools/__init__.py`.** The optimiser is *not* a separate ML library — it is the
small rule set in `optimizer/rules.py` which the LLM calls and explains.

## Step 10 — Run the API and dashboard

```bash
python scripts/07_run_api.py
```

- Dashboard: <http://localhost:8000> → sign-in page → dashboard (how to use it: `docs/USER_GUIDE.md`)
- `--lan` lets a phone on the same Wi-Fi open it at `http://<laptop IP>:8000`; `--production`
  is for a server (no auto-reload, behind Caddy). Putting it online: `docs/DEPLOYMENT_GUIDE.md`
- Interactive API docs: <http://localhost:8000/docs>
- Telegram alerts from the dashboard: `GET /alerts`, `GET /alerts/preview/{kind}`,
  `POST /alerts/send/{kind}` with kind = `test`, `morning`, `decision`, `anomaly`, `daily_report`

**Automatic alerts (autopilot, `api/autopilot.py`).** Started with the server
(`AUTO_ALERTS=true`, the default). It checks every minute and, every `AGENT_INTERVAL_MINUTES`
(5), makes a fresh store / sell / use decision. It sends the morning forecast (7 AM), energy
decisions (when they change to store or sell, 7 AM–9 PM, ≥3 h apart), low-output alerts
(daylight, ≥`ANOMALY_DROP_THRESHOLD`%, once per panel per day) and the daily report (8 PM).
The rules are imported from `simulation/replay.py`, so the replay results in Chapter 4
describe exactly what the live system does. What was sent is stored in
`artifacts/autopilot.json`, so a restart never repeats a message; a failed send is retried
after 15 minutes. `GET /alerts/auto` returns the schedule and when each alert was last sent.
The automatic decision uses the rules optimiser; the LLM agent still runs when you press
**Run SuriaMind** or use `06_run_agent.py --loop`, so DeepSeek isn't billed every 5 minutes.

**Sign-in (single homeowner, no admin).** The first person to open SuriaMind creates the
home's account in the browser; after that, sign-up is closed (`POST /auth/setup` answers
409). A forgotten password is reset on the sign-in page with the **recovery code** shown when
the account was made. Settings lets the homeowner change their name and password and make a
new recovery code. `scripts/10_create_user.py` remains as a terminal backup. How it works, for
Chapter 3/4:

- Passwords are hashed with **scrypt** (Python standard library) and a random salt in
  `artifacts/users.db`; they are never stored or logged in plain text. Checks take the same
  time whether or not the username exists.
- Signing in sets an **HMAC-SHA256 signed cookie** (`HttpOnly`, `SameSite=Lax`, 12 hours).
  The signing key comes from `SESSION_SECRET` in `.env` (32+ characters) or is generated once
  into `artifacts/.session_secret`. Set `COOKIE_SECURE=true` once served over HTTPS.
- The recovery code (16 characters, about 80 bits, no look-alike letters) is stored only as
  a scrypt hash, works once, and is replaced each time it is used. Wrong codes take the same
  time and give the same answer whether or not the username exists.
- Changing the password signs out every other device (the cookie carries a
  `session_version`); the device that changed it gets a fresh cookie.
- Every page and API route except `/login`, `/auth/login`, `/auth/status`, `/auth/setup`,
  `/auth/recover`, `/health` and the fonts needs that cookie: pages redirect to `/login`, the
  API returns 401.
- 5 wrong passwords (or recovery codes) in a row lock that username for 60 seconds (429).
- The name on the dashboard and in Telegram messages is the account's name; `HOMEOWNER_NAME`
  in `.env` is only used before an account exists.
- Routes: `GET /login`, `GET /auth/status`, `POST /auth/setup`, `POST /auth/login`,
  `POST /auth/recover`, `POST /auth/logout`, `GET`/`PATCH /auth/me`, `POST /auth/password`,
  `POST /auth/recovery-code`.

Works **without** a DeepSeek key (rules mode); with a key, `/agent/run` also runs the full
LLM agent. Photo upload → `/vision/analyse` → fault diagnosis (+ Telegram photo alert).

## Step 11 — Test and lint

```bash
pip install -r requirements-dev.txt
pytest -q          # 156 tests, offline, no keys needed
ruff check .
```

Run `pytest` after every change. The tests use a scripted fake LLM to verify the agent loop
without network access, and check that the dashboard's JSON still matches what
`frontend/index.html` expects.

## Step 12 — Use Git properly

```bash
git init
git add . && git commit -m "Project skeleton"
```

`.gitignore` already excludes `.env` (your secrets), datasets, trained models, uploads and
`memory.db`. **Never commit `.env`.** Suggested rhythm: one commit per guide step
(`git commit -m "Step 5: preprocessing pipeline"`), which doubles as evidence of progress
for your supervisor.

## Step 13 — Full simulation with real data and Telegram alerts

This replays your **real** dataset hour by hour, as if it were happening live, and sends
the alerts to your phone. It is your system-level demo and gives you Chapter 4 results.

**Before you start:** real `merged_hourly.csv` (Step 5), trained models (Steps 6–7), and
Telegram set up in `.env` (Step 9b). It refuses synthetic demo data unless you pass
`--allow-demo`.

```bash
python scripts/09_test_telegram.py              # 1. "Telegram is connected" on your phone
python scripts/08_simulate.py --dry-run         # 2. rehearse: messages printed, nothing sent
python scripts/08_simulate.py --speed 2         # 3. the real thing: 2 s per simulated hour
```

What happens for each simulated day (only the 20 % **test** days the models never saw):

| Time | What the system does | Message on your phone |
|---|---|---|
| 07:00 | Prophet forecasts the day | ☀️ Good morning — forecast, best hours, battery |
| Daytime | Isolation Forest checks every hour | 🟡/🔴 Low output — only if ≥15 % shortfall, max 1 per 6 h |
| Fault found | YOLOv8 diagnoses a panel photo | Photo + fault type + recommendation |
| Any hour | Store / sell / use decision, battery simulated | 🔋/💸 only for store or sell, never 21:00–07:00 |
| 20:00 | Day totals | 📊 Daily report (+ DeepSeek note with `--narrate`) |

Every message starts with **"🧪 Replay · <simulated date and time>"**, so replays are never
confused with live alerts. A 3-day run sends about 12–15 messages.

**The injected fault.** Real data has no labelled faults, so on replay day 2 the script
cuts output by 55 % from 10:00 to 15:00 ("simulated soiling"), exactly like the evaluation
in Step 6. The summary reports how many of those hours were detected. Use `--no-fault` to
turn it off and `--fault-image path.jpg` to choose the photo (by default it takes the first
image in a `dust`/`bird_droppings` folder).

**Useful options:** `--days 5`, `--start-day 2`, `--speed 0` (as fast as possible),
`--narrate` (one DeepSeek call per day), `--max-messages 60`.

**Output — your Chapter 4 evidence** in `artifacts/results/simulation/<run>/`:

- `hourly.csv` — every simulated hour: solar, demand, decision, battery, flows, anomaly flag
- `summary.json` — totals for three policies run on the *same* hours:
  - `suriamind` (your system), `passive_no_battery` (today's typical home, Chapter 1),
    `self_consumption` (same battery, fixed rule)
  - injected-fault detection counts and the messages sent

Report whatever the numbers show. If `self_consumption` matches or beats `suriamind`, that is
a valid finding to discuss (the rules are deliberately simple), not something to hide.

> **Assumptions to state in Chapter 4** (all in `.env`, change them to current values):
> household demand is a **simulated** 12 kWh/day profile (shaped by the data.gov.my monthly
> seasonality if `tnb_domestic.csv` exists); tariffs are RM 0.40 import, RM 0.45/0.30 export;
> 10 kWh battery; and the recorded weather is used as a *perfect* weather forecast.

---

## "I want to change X" cheat sheet

| Change | Edit |
|---|---|
| Battery/price thresholds | `.env` (or `optimizer/rules.py` for the fixed 8 kWh / 60 % limits) |
| Location | `LATITUDE`/`LONGITUDE` in `.env` |
| Household size | `HOUSEHOLD_KWP` in `.env` |
| Agent personality / policy text | `agent/prompts.py` |
| Fault types and advice text | `vision/classes.py` |
| Telegram message wording | `alerts/templates.py` |
| Add an API endpoint | new file in `api/routes/`, register in `api/main.py` |
| Swap Prophet for LSTM | new `models/lstm.py` with the same `train/forecast/save/load`; change `services/forecast.py` |
| Swap DeepSeek for another LLM | `agent/graph.py → get_llm()` + `.env` |
| Simulation tariffs, battery, demand | `.env` (`IMPORT_TARIFF_RM`, `BATTERY_CAPACITY_KWH`, …) |
| Which alerts the simulation sends | `simulation/replay.py` (constants at the top) |

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: suriamind` | Run `pip install -e .` inside the activated venv |
| `Merge produced 0 rows` | NASA dates ≠ Kaggle dates — redo Step 4b with 20200515–20200617 |
| Prophet install fails on Windows | Use Python 3.10–3.12; `pip install --upgrade pip` first; or run the project in WSL |
| `No class folders found` | Images must be in `data/raw/panel_images/<class>/` (Step 4d) |
| Dashboard shows "Cannot connect" | API not running — `python scripts/07_run_api.py` |
| Weather says `source: fallback` | Offline or Open-Meteo unreachable — the system still runs on a labelled estimate |
| Vision says `method: heuristic` | YOLOv8 not trained yet (Step 7) |
| Agent: "DEEPSEEK_API_KEY is not set" | Add the key to `.env` (Step 9a) |
| Telegram messages not arriving | Message your bot once first; check token and chat id |
| Simulation: "SYNTHETIC demo data" | Rebuild real data: `02_preprocess.py tabular` (Step 5) |
| Simulation: "No complete days to replay" | Too many missing hours; try `--all-data` |

## What has and has not been verified

Built and tested in a sandbox with **no internet and no GPU**:

- ✅ Verified: preprocessing (on fixture files), Prophet training/saving/forecasting,
  Isolation Forest + evaluation, optimiser rules, API endpoints and dashboard serving,
  agent graph wiring with a fake LLM, image upload validation, the replay simulation
  (energy accounting, alert rules, Telegram request format and rate-limit retry, using
  Kaggle- and NASA-format test files for 15 May – 17 Jun 2020), the dashboard in Chrome
  (desktop and mobile, every tab, no console errors), sign-in and sign-out in Chrome,
  automatic alerts against a stand-in Telegram server, browser sign-up, recovery code,
  settings, light and dark themes on desktop and phone, marking bird droppings on a real
  photo (and the model-focus boxes with a small YOLOv8 classifier trained here on generated
  images), all 156 tests, lint.
- ⚠ **Not run here — you must try these on your machine:** downloading from NASA POWER
  and data.gov.my; reading the *real* Kaggle CSVs (column names follow the dataset's
  documented format, but confirm); **training YOLOv8 on your real photo set** (the code
  path was run here only on a tiny generated set); live DeepSeek calls; **actual delivery of Telegram messages to a phone**.
  If any of these misbehave, the error message will name the step — bring it to your
  supervisor or back here.
