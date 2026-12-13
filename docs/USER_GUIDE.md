# SuriaMind user guide

How to start SuriaMind, use the dashboard, and get its alerts on Telegram.
For building the system (data, training, evaluation) see `DEVELOPMENT_GUIDE.md`.

---

## Part 1 — Start SuriaMind

### Step 1. Open the project

Unzip `suriamind_project.zip`, open the `suriamind` folder in VS Code, then open a terminal
(**Terminal → New Terminal**).

### Step 2. Turn on the virtual environment

First time only, create it:

```bash
python -m venv .venv
```

Every time, turn it on:

| Windows (PowerShell) | Mac / Linux |
|---|---|
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

You'll see `(.venv)` at the start of the terminal line.

### Step 3. Install (first time only)

```bash
pip install -r requirements.txt
pip install -e .
copy .env.example .env          # Mac/Linux: cp .env.example .env
```

### Step 4. Train the models (first time, and after every code update)

With your real data in place (development guide, Steps 4–5):

```bash
python scripts/03_train_models.py
```

> Updating from an older version? Run this again. SuriaMind recognises models trained by
> older code, ignores them, and prints *"run scripts/03_train_models.py again"*.

### Step 5. Start the server

```bash
python scripts/07_run_api.py
```

Leave this terminal open. It runs SuriaMind. Press `Ctrl+C` to stop it.

### Step 6. Create your account (first time only)

Go to **<http://localhost:8000>** in Chrome or Edge. The first time, SuriaMind shows
**Create your home's account**:

![Create account page](images/00-create-account.png)

1. **Your name**: shown on the dashboard ("Haziq's home") and in Telegram messages.
2. **Username**: 3–32 lowercase letters, numbers, `.`, `_` or `-`.
3. **Password**: at least 8 characters, typed twice. **Show** lets you check it.
4. Press **Create account**.

SuriaMind then shows your **recovery code**, once:

![Recovery code](images/00-recovery-code.png)

Press **Copy code** or **Download as a file** and keep it somewhere safe. If you forget your
password, this code lets you set a new one. Tick **I've saved my recovery code** and press
**Continue to my dashboard**.

SuriaMind has one account per home. As soon as it exists, the create page is closed:
anyone else who opens SuriaMind only sees **Sign in**.

### Step 7. Sign in (every other time)

Open **<http://localhost:8000>**, enter your username and password, and press **Sign in**.

![Sign-in page](images/00-sign-in.png)

- You stay signed in for 12 hours, then SuriaMind asks you to sign in again.
- **Sign out** is at the bottom of the side menu, or in **Settings** on a phone.
- After 5 wrong passwords in a row, sign-in pauses for one minute.
- The **Dark mode** / **Light mode** button (top right) switches the look. SuriaMind
  remembers your choice on that device.

**Forgot your password?** On the sign-in page press **Use your recovery code**. Enter your
username, the recovery code and a new password. You're signed in straight away, and
SuriaMind shows a **new** recovery code: the old one is used up, so save the new one.

| What you see | Fix |
|---|---|
| *Wrong username or password.* | Check both. Usernames are lowercase |
| *That username and recovery code don't match.* | Check the code; dashes and capital letters don't matter |
| *Too many wrong attempts. Try again in … seconds.* | Wait, then try again |
| Lost both the password and the recovery code | On the computer running SuriaMind: `python scripts/10_create_user.py --username <you> --reset` |

---

## Part 2 — Use the dashboard

### Getting around

On a laptop, the **side menu** on the left has every page: Today, Forecast, Panels,
Panel scan, Alerts and Settings. At its bottom are the Telegram status, the
**Dark mode** / **Light mode** button and **Sign out**. On a phone the same pages are in the
**bar at the bottom**, and the light/dark button is next to **Run** at the top.

### Today

![Today view](images/01-today.png)

- **Generating now:** what all panels produce together this moment.
- **The sun arc:** today's path of the sun over Shah Alam, from sunrise to sunset. The
  gold line is the part of the day already passed, and the sun marks the current time.
- **The row below:** battery level, energy generated and used today, and the bill savings.
- **Next 24 hours:** expected solar per hour. The gold bar is this hour.
- **Panels:** each panel against what the current sunlight allows. More than 15% below
  is flagged.
- **What SuriaMind did:** every decision and photo check, newest first.

> The battery, household use and savings are simulated, because no inverter is connected.
> The note at the bottom of the page says so. Say the same in your report.

### Run SuriaMind

SuriaMind checks the weather, forecasts the next 24 hours and decides whether to **store**,
**sell** or **use** your energy by itself every 5 minutes while the server is running.
Press **Run SuriaMind** (top right) to do it straight away.

![After pressing Run SuriaMind](images/02-run.png)

The pop-up at the bottom says who decided:

- **"decided by rules"** when there is no DeepSeek key
- **"decided by AI agent"** when `DEEPSEEK_API_KEY` is set in `.env`

### Forecast

![Forecast view](images/03-forecast.png)

- **The chart:** 72 hours of expected solar.
- **The label on the right:** which model produced the chart. **Prophet model** means your
  trained model. **Physics estimate** means it hasn't been trained yet.
- **Weather now:** shows **Live from Open-Meteo** when you're online.

### Panels

![Panels view](images/04-panels.png)

### Panel scan

1. Open **Panel scan**.
2. Click the box and choose a photo of a panel (or drag one in).
3. Pick which panel it is, then press **Check this panel**.

![Panel scan result](images/05-scan.png)

The result shows the photo with the fault marked on it, then how urgent it is, the
confidence and what to do.

- **Boxes on the photo.** For bird droppings, each spot gets its own numbered box labelled
  **Bird dropping**. For other faults, the boxes show the areas the model relied on most for
  its answer (**Model focus**). If nothing stands out, the label covers the whole photo.
- **Download this image** saves the marked photo, ready for your report.
- **Score for every class** shows how sure the model is about each fault type.
- **Checked by** tells you whether the YOLOv8 model did the check, or a quick brightness check
  because the vision model isn't trained yet.

If a fault is found and Telegram is connected, the marked photo and result are also sent to
your phone.

**Not a solar panel?** If the photo shows something else (a person, a pet, a rubbish pile),
SuriaMind shows **Not a solar panel** instead of a result. Nothing is saved, logged or sent
to Telegram. Take a new photo with the panel filling most of the picture, in daylight.

### Settings

![Settings page](images/11-settings.png)

- **Your name:** change the name shown on the dashboard and in Telegram messages.
- **Appearance:** Light, Dark, or **Match my device** (follows your phone or laptop setting).
- **Change password:** needs your current password. Other phones and computers that are
  signed in are signed out; this one stays signed in.
- **Recovery code:** lost it, or made your account before version 3.4? Enter your password and
  press **Make a new recovery code**. Save it: it is shown once, and the old one stops working.
- **Account:** your username, whether Telegram is connected, and **Sign out**.

![Dark mode on a phone](images/12-phone-dark.png)

---

## Part 3 — Get the alerts on Telegram

### Step 1. Create your bot

1. In Telegram, search **@BotFather** (blue tick) and send `/newbot`.
2. Give it a name, e.g. `SuriaMind Alerts`, then a username ending in `bot`, e.g.
   `ammar_suriamind_bot`.
3. Copy the **token** it sends, e.g. `123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ`.

### Step 2. Get your chat Id

Search **@userinfobot**, send `/start`, and copy the number after **Id**, e.g. `987654321`.

### Step 3. Press Start in your bot

Open the bot you just created and press **Start**. Bots cannot message you first, so if
you skip this, no alert will arrive.

### Step 4. Put both into `.env`

Open `.env` (not `.env.example`) and fill in:

```
TELEGRAM_BOT_TOKEN=123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ
TELEGRAM_CHAT_ID=987654321
```

No spaces around `=` and no quotes. Save the file.

### Step 5. Restart the server

In the server terminal press `Ctrl+C`, then run `python scripts/07_run_api.py` again.
`.env` is only read when the server starts.

### Step 6. Check the connection

Refresh the dashboard. The status at the bottom of the side menu (on a phone: **Settings → Account**)
changes from **Telegram not set up** to
**Telegram connected**.

You can also test it from the terminal:

```bash
python scripts/09_test_telegram.py
```

### Step 7. Alerts now arrive by themselves

Once Telegram is connected you don't need to press anything. While the server is running,
SuriaMind makes a new store / sell / use decision every 5 minutes and sends these alerts
on its own:

| Alert | What it says | Sent automatically |
|---|---|---|
| Morning forecast | Expected kWh for the next 24 hours, best hours for appliances, battery | Every day at 7 AM (still sent until 9:59 AM if the server started late) |
| Energy decision | Store or sell, with the reason | When the decision changes to store or sell, 7 AM–9 PM, at most once every 3 hours. "Use" is the normal state, so it stays quiet |
| Low output | A panel is producing less than the sunlight allows | In daylight, when a panel is 15% or more below what the sunlight allows. Once a day per panel |
| Daily report | Generated, used, sold, saved, tomorrow's forecast | Every day at 8 PM (until 10:59 PM if the server started late) |
| Panel fault (photo) | Photo, fault type, confidence, recommendation | Straight after a panel scan finds a fault |

Open **Alerts** to see this list with **On** beside it, and when each alert was last
sent.

![Automatic alerts on](images/10-auto-on.png)

- Each alert is sent once. Restarting the server doesn't send the morning forecast or the
  daily report again on the same day.
- If Telegram can't be reached, SuriaMind tries again 15 minutes later.
- The server must keep running. If you close the terminal or your laptop sleeps, nothing is
  sent until it is running again. For a real home, run it on a computer or server that
  stays on.
- To stop automatic alerts, put `AUTO_ALERTS=false` in `.env` and restart the server.

### Step 8. Send one now (for a test or a demo)

The rest of the **Alerts** page lets you see and send any alert straight away,
without waiting for its time. While Telegram isn't connected, the page shows the setup
steps at the top; once it is, they disappear.

![Telegram alerts page before setup](images/06-alerts-setup.png)

1. **Choose an alert** under **Send one now**. The phone on the right shows exactly what
   Telegram will display, before anything is sent.

   ![Morning forecast preview](images/07-preview-morning.png)

2. Press **Send to Telegram**. The message arrives in your bot's chat within a few seconds.
3. **Recently sent** lists every alert, automatic or not, and whether Telegram accepted it.

![After sending](images/08-sent.png)

**Low output** can only be sent while a panel is actually underperforming; at night the page
says there is nothing to report. The **Connection test** is also sent by
`python scripts/09_test_telegram.py`. With a DeepSeek key, the AI agent can add its own
short **AI agent note** when it decides something needs your attention (Part 5).

### If nothing arrives

| What you see | Fix |
|---|---|
| Pill still says *Telegram not set up* | You edited `.env.example`, or didn't restart the server |
| *Automatic alerts: Off* | `AUTO_ALERTS=false` is in `.env`. Change it to `true` and restart the server |
| No morning forecast or daily report | The server wasn't running at that time, or the computer was asleep |
| *Telegram did not accept the message* | Token or chat Id is wrong, or you didn't press **Start** in your bot |
| The message arrives in a different chat | `TELEGRAM_CHAT_ID` is someone else's Id; use the one from @userinfobot |
| Nothing at all, no error | Check your internet connection; Telegram must be reachable |

Keep the token private. Anyone who has it can control your bot. If it leaks, send
`/revoke` to @BotFather and put the new token in `.env`.

---

## Part 4 — Run the full simulation with alerts

This replays your real data hour by hour, as if it were happening now, and sends every
alert type to Telegram. It follows the same rules as the automatic alerts (Part 3, Step 7),
so you can show a whole day of alerts in a few minutes instead of waiting for 7 AM and 8 PM.
Use it for your demo and your Chapter 4 results.

```bash
python scripts/08_simulate.py --dry-run     # rehearse: messages print in the terminal
python scripts/08_simulate.py --speed 2     # send to Telegram, 2 seconds per simulated hour
```

Three simulated days take about 2.5 minutes and send about 13 messages. Each starts with
**🧪 Replay** and the simulated date and time, so you can tell them apart from live alerts.
Results are saved in `artifacts/results/simulation/`. Details are in the development guide,
Step 13.

---

## Part 5 — Turn on the AI agent (optional)

Put your key in `.env` as `DEEPSEEK_API_KEY=...` and restart the server. Then:

- **Run SuriaMind** in the dashboard uses the AI agent, and the pop-up says "decided by
  AI agent".
- `python scripts/06_run_agent.py` runs one agent cycle in the terminal and shows which
  tools it called.
- `python scripts/08_simulate.py --speed 2 --narrate` adds a short AI-written note to each
  daily report.

DeepSeek charges per use; a few runs cost a fraction of a cent. Check your balance on
platform.deepseek.com.

---

## Suggested order for a live demo

1. Start the server, sign in and open the dashboard (**Today**). Switch to dark mode once to
   show the theme. Explain the sun arc and the numbers.
2. Press **Run SuriaMind** and read the decision.
3. **Forecast** → show it comes from your Prophet model.
4. **Panel scan** → check a dusty-panel photo; the result also arrives on your phone.
5. **Alerts** → show **Automatic alerts: On**, then preview the morning forecast, press
   **Send to Telegram** and show your phone.
6. In a terminal, `python scripts/08_simulate.py --speed 1 --days 1` and let the alerts arrive
   while you talk.
