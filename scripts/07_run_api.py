"""Step 10 — start SuriaMind (API + dashboard + automatic alerts).

    python scripts/07_run_api.py                  # on your laptop: http://localhost:8000
    python scripts/07_run_api.py --lan            # also reachable from your phone on the same Wi-Fi
    python scripts/07_run_api.py --production     # on a server, behind Caddy (docs/DEPLOYMENT_GUIDE.md)

Development mode restarts the server when you save a file. Production mode doesn't,
and only listens on 127.0.0.1 so the outside world reaches it through Caddy (HTTPS).
"""
import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true",
                    help="listen on all network interfaces (phones on the same Wi-Fi can open it)")
    ap.add_argument("--production", action="store_true",
                    help="no auto-reload; listen on 127.0.0.1 only (use behind Caddy)")
    a = ap.parse_args()
    if a.lan and a.production:
        ap.error("--lan and --production can't be used together")
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    print(f"SuriaMind: open http://localhost:{a.port}" + ("" if not a.lan else
          f"  (or http://<this computer's IP>:{a.port} from your phone)"))
    uvicorn.run("suriamind.api.main:app", host=host, port=a.port, reload=not a.production,
                proxy_headers=True, forwarded_allow_ips="127.0.0.1")


if __name__ == "__main__":
    main()
