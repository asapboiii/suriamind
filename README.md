# SuriaMind

Agentic AI system with computer vision for autonomous residential solar energy
management and fault detection — Shah Alam, Selangor (UiTM CSP600 Final Year Project).

| Capability | Tool | Code |
|---|---|---|
| Solar forecasting (24–72 h) | Prophet | `src/suriamind/models/forecasting.py` |
| Output anomaly detection | Isolation Forest | `src/suriamind/models/anomaly.py` |
| Panel fault detection from photos | YOLOv8 | `src/suriamind/vision/` |
| Store / sell / use decision | Rule-based optimiser (called by the agent) | `src/suriamind/optimizer/rules.py` |
| Reasoning loop | LangGraph + DeepSeek V3 | `src/suriamind/agent/` |
| Alerts | Telegram Bot, sent automatically by the server's autopilot | `src/suriamind/alerts/`, `src/suriamind/api/autopilot.py` |
| API + dashboard | FastAPI + HTML | `src/suriamind/api/`, `frontend/` |

- **Using the system** (dashboard + Telegram alerts): [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)
- **Putting it online** (demo link, or a free 24/7 server with HTTPS): [`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md)
- **Building it step by step** (data, training, evaluation): [`docs/DEVELOPMENT_GUIDE.md`](docs/DEVELOPMENT_GUIDE.md)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env                 # Windows: copy .env.example .env

python scripts/00_check_env.py       # what is installed / what is missing
python scripts/make_demo_data.py     # synthetic data, to try the pipeline today
python scripts/03_train_models.py
python scripts/07_run_api.py         # open http://localhost:8000: create your account, then sign in
```

Full simulation on real data with Telegram alerts (guide, Step 13):

```bash
python scripts/09_test_telegram.py
python scripts/08_simulate.py --speed 2
```

## Project layout

```
suriamind/
├── src/suriamind/              # the application (an installable Python package)
│   ├── config.py             # paths + settings (the ONLY place that reads .env)
│   ├── data/                 # download.py · preprocess.py · synthetic.py
│   ├── models/               # forecasting.py · anomaly.py · store.py
│   ├── vision/               # classes.py · train.py · predict.py · evaluate.py
│   ├── optimizer/            # rules.py  (store / sell / use)
│   ├── services/             # weather.py · forecast.py · anomaly.py · memory.py · users.py
│   ├── alerts/               # telegram.py · templates.py · notify.py
│   ├── agent/                # state.py · prompts.py · graph.py · runner.py · tools/
│   ├── evaluation/           # scenarios.py
│   ├── simulation/           # replay.py · battery.py · household.py · notifier.py · narrator.py
│   └── api/                  # main.py · auth.py · schemas.py · dashboard_state.py · routes/
├── scripts/                  # numbered command-line steps (00 … 10)
├── tests/                    # pytest suite (runs offline, no API keys)
├── frontend/                 # dashboard (index.html, login.html + bundled font)
├── data/{raw,processed,live} # datasets (git-ignored)
├── artifacts/{models,results,uploads}   # trained models, metrics, uploads (git-ignored)
├── deploy/                   # server files: systemd service + Caddy (HTTPS)
├── docs/                     # user, development and deployment guides
├── pyproject.toml · requirements*.txt · .env.example · .gitignore
```

Rule of thumb: **`src/` holds logic, `scripts/` are thin entry points that call it,
`tests/` prove it works.** Nothing in `scripts/` contains real logic.

## Testing

```bash
pip install -r requirements-dev.txt
pytest          # 155 tests, offline
ruff check .    # style
```
