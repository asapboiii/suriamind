# Deploying SuriaMind

Two ways to put SuriaMind online, both free:

| | Option A: demo link from your laptop | Option B: your own server, 24/7 |
|---|---|---|
| Time | 10 minutes | 1–2 hours, once |
| Cost | Free | Free (Oracle Cloud Always Free) |
| Address | Random `https://….trycloudflare.com`, new each time | Your own, e.g. `https://suriamind-ahmad.duckdns.org` |
| Runs when your laptop is off | No | Yes, so the 7 AM and 8 PM alerts always go out |
| Good for | Showing your supervisor or examiner on their phone | A real trial in a home |

> **Before real households use it:** collecting real people's data needs your supervisor's
> approval and must follow the PDPA (consent, what you store, how long you keep it).
> Never put your `.env` file, `artifacts/users.db` or `artifacts/.session_secret` on GitHub
> or share them.

---

## Option A — Share a demo link from your laptop

1. Start SuriaMind as usual and check that you can sign in at <http://localhost:8000>:
   ```bash
   python scripts/07_run_api.py
   ```
2. Install `cloudflared` (once):
   - **Windows:** download `cloudflared-windows-amd64.msi` from Cloudflare's downloads page
     (developers.cloudflare.com/tunnel/downloads) and run it.
   - **Mac:** `brew install cloudflared`
3. Open a **second** terminal and run:
   ```bash
   cloudflared tunnel --url http://localhost:8000
   ```
4. After a few seconds it prints an address like `https://random-words.trycloudflare.com`.
   Open it on any phone or computer, then sign in.

Leave both terminals open. Press `Ctrl+C` in the second one to take the link down.

- Cloudflare's own documentation says these quick links are for testing, not production,
  with no uptime guarantee.
- The address changes every time you start the tunnel.
- Create your account on <http://localhost:8000> **before** you share the link: the first
  visitor creates the home's only account. After that, anyone with the link sees the
  sign-in page and nothing else.
- Automatic Telegram alerts still only go out while your laptop is on and awake.

---

## Option B — Run it 24/7 on a free cloud server

This uses Oracle Cloud's Always Free tier: an Arm server with 2 CPU cores and 12 GB of memory
at no cost. That is enough for SuriaMind, including YOLOv8 and Prophet. HTTPS comes from
Caddy, and a free DuckDNS address points to the server.

Commands in `this style` that start with `sudo`, `cd`, `git` or `python` run **on the server**
(after Step B5) unless the step says "on your laptop".

### B1. Put your code on GitHub (on your laptop)

1. On github.com, create a **private** repository called `suriamind` with no README.
2. In the `suriamind` folder on your laptop:
   ```bash
   git init
   git add .
   git status
   ```
3. Check the list `git status` shows. It must **not** include `.env`, `artifacts/users.db`,
   `artifacts/.session_secret` or anything in `data/raw/`. The project's `.gitignore` already
   keeps them out; if you see one, stop and ask before going on.
4. Then:
   ```bash
   git commit -m "SuriaMind 3.2"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/suriamind.git
   git push -u origin main
   ```

### B2. Create the server

1. Sign up at cloud.oracle.com (Free Tier). Oracle asks for a card to check your identity;
   Always Free resources are not charged. Pick **Singapore** as your home region (closest to
   Malaysia). You can't change it later.
2. **Compute → Instances → Create instance.**
   - **Image:** Canonical Ubuntu 24.04
   - **Shape:** Ampere, `VM.Standard.A1.Flex`, **2 OCPUs, 12 GB memory**
   - **SSH keys:** choose *Generate a key pair* and **download the private key**. Keep it safe;
     it is the only way into the server.
3. Press **Create**. When it shows *Running*, copy its **Public IP address**.

If Oracle says it is *out of capacity*, try again later or pick another availability domain.

### B3. Open the web ports

Oracle blocks web traffic in two places. Open both.

1. **In the Oracle console:** open your instance → its **subnet** → **Security List** →
   **Add Ingress Rules**. Add two rules with source `0.0.0.0/0`, protocol TCP, destination
   port `80`, then the same for port `443`.
2. **On the server** (after you log in, Step B5):
   ```bash
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
   sudo netfilter-persistent save
   ```

Don't open port 8000. SuriaMind only listens inside the server; Caddy is the way in.

### B4. Get a free web address

1. Sign in at duckdns.org (with Google or GitHub).
2. Add a subdomain, e.g. `suriamind-ahmad`, and set its IP to your server's **public IP**.
   Your address is now `suriamind-ahmad.duckdns.org`.

### B5. Log in to the server (on your laptop)

Move the downloaded key into your `.ssh` folder, then:

```bash
ssh -i ~/.ssh/ssh-key-2026-12-08.key ubuntu@YOUR-SERVER-IP
```

On Windows PowerShell, use `$HOME\.ssh\...` for the path. If it complains the key is
"unprotected", make sure only your user can read the file.

### B6. Install SuriaMind

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git
sudo timedatectl set-timezone Asia/Kuala_Lumpur

cd ~
git clone https://github.com/YOUR-USERNAME/suriamind.git
cd suriamind
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

The first `pip install` gets the CPU-only version of PyTorch, which is much smaller. Without
it, pip downloads GPU libraries (several GB) that this server can't use. If that line fails,
skip it: the next one installs a version that works, just a bigger download.

`git clone` asks for your GitHub username and a password. For the password, create a
**fine-grained personal access token** on GitHub (Settings → Developer settings), allowed
to read only this repository, and paste it.

The install takes several minutes, because PyTorch and Prophet are large.

### B7. Copy your trained models (on your laptop)

Trained models are not on GitHub (they are rebuilt from data). Copy yours across. In the
`suriamind` folder on your laptop:

```bash
scp -i ~/.ssh/ssh-key-2026-12-08.key -r artifacts/models ubuntu@YOUR-SERVER-IP:~/suriamind/artifacts/
```

If you also want to run the replay simulation on the server, copy `data/processed` the same
way.

### B8. Settings and your account

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
nano .env
```

In `.env`, set:

```
DEEPSEEK_API_KEY=your key
TELEGRAM_BOT_TOKEN=your token
TELEGRAM_CHAT_ID=your chat id
SESSION_SECRET=the long line the python command printed
COOKIE_SECURE=true
AUTO_ALERTS=true
```

Save with `Ctrl+O`, `Enter`, then exit with `Ctrl+X`. Then:

```bash
python scripts/00_check_env.py
```

Every line under **Packages** and **Configuration (.env)** should show ✓, and so should the
trained models you copied in B7 under **Data and models** (raw data files can show ✗; the
server doesn't need them).

### B9. Keep it running

```bash
sudo cp deploy/suriamind.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now suriamind
systemctl status suriamind
curl http://127.0.0.1:8000/health
```

`status` should say **active (running)** and `curl` should print `"status":"ok"`. SuriaMind
now starts by itself after a crash or a reboot. To watch its log: `journalctl -u suriamind -f`
(`Ctrl+C` to stop watching).

The service file assumes the user `ubuntu` and the folder `/home/ubuntu/suriamind`. Both
are true on Oracle's Ubuntu image; change them in the file if yours differ.

### B10. HTTPS with Caddy

```bash
sudo apt install -y caddy
sudo cp deploy/Caddyfile /etc/caddy/Caddyfile
sudo nano /etc/caddy/Caddyfile
```

Change `your-name.duckdns.org` on the first line to your address, save, then:

```bash
sudo systemctl reload caddy
```

Caddy gets a free HTTPS certificate and renews it by itself. This needs ports 80 and 443 open
(Step B3) and your DuckDNS address pointing at the server (Step B4).

### B11. Check it

1. Open `https://suriamind-ahmad.duckdns.org` **straight away**, before you share the
   address. It shows **Create your home's account** with a padlock in the address bar.
   Create the account and save the recovery code. The first visitor creates the only
   account, so do this yourself first; after that, sign-up is closed.
2. **Alerts** should show **Automatic alerts: On**.
3. Under **Send one now**, send the **Connection test**. It should reach your phone.
4. Next morning at 7 AM, the morning forecast should arrive without anyone touching the
   laptop.

---

## Day-to-day on the server

| Task | Command |
|---|---|
| Update to your latest code | `cd ~/suriamind && git pull && source .venv/bin/activate && pip install -r requirements.txt && sudo systemctl restart suriamind` |
| Restart after changing `.env` | `sudo systemctl restart suriamind` |
| See the log | `journalctl -u suriamind -f` |
| Forgot the password | Use **Use your recovery code** on the sign-in page. Lost that too: `cd ~/suriamind && source .venv/bin/activate && python scripts/10_create_user.py --username <you> --reset` |
| Back up accounts and history (on your laptop) | `scp -i KEY ubuntu@IP:~/suriamind/artifacts/*.db .` |

## If something goes wrong

| What you see | Fix |
|---|---|
| Browser can't reach the address at all | Port 80/443 not open: check both places in B3, and DuckDNS has the right IP |
| Caddy log says it can't get a certificate | Same as above. `sudo journalctl -u caddy -n 50` shows the reason |
| *502 Bad Gateway* | SuriaMind isn't running: `systemctl status suriamind` and `journalctl -u suriamind -n 50` |
| Sign-in works, then you're signed straight out | `COOKIE_SECURE=true` without HTTPS. Open the `https://` address, not `http://IP` |
| Morning forecast arrives at 3 PM | Server time zone. The service file sets `TZ=Asia/Kuala_Lumpur`; check you used it |
| `pip install` fails on a package | Make sure you chose Ubuntu 24.04 in B2, then run `pip install -r requirements.txt` again |

## Keep in mind

- **Oracle may reclaim idle free servers.** Oracle says it can reclaim Always Free instances
  that stay very quiet (CPU, network and memory use under 20%) for 7 days. SuriaMind is light,
  so check Oracle's Always Free page and keep backups.
- **Oracle can change the free tier.** It halved the Arm allowance in June 2026 (to 2 cores,
  12 GB). Check its Always Free page before you start.
- **The battery, household use and savings are still simulated.** Deploying doesn't connect
  a real inverter; reading a real inverter's data is future work.
