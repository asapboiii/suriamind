"""Backup tool: create the dashboard account, or reset its password, from a terminal.

Normally you don't need this: open http://localhost:8000 and create the account on
the page, and use your recovery code there if you forget the password.

    python scripts/10_create_user.py                      # asks for username, name, password
    python scripts/10_create_user.py --username haziq --name "Haziq"
    python scripts/10_create_user.py --username haziq --reset

The password is typed without being shown and is never written to disk.
Resetting it signs the user out everywhere.
"""
import argparse
import getpass
import sys

from suriamind.services import users


def ask_password(username: str) -> str:
    for _ in range(3):
        first = getpass.getpass(f"Password (at least {users.MIN_PASSWORD} characters): ")
        try:
            users.validate(username, first)
        except users.AccountError as exc:
            print(f"  {exc} Try again.")
            continue
        if first != getpass.getpass("Type it again: "):
            print("  The two passwords don't match. Try again.")
            continue
        return first
    raise SystemExit("No valid password after three tries. Nothing was changed.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--username")
    ap.add_argument("--name", help="name shown in the dashboard, e.g. Ahmad")
    ap.add_argument("--reset", action="store_true", help="set a new password for an existing account")
    a = ap.parse_args()

    username = users.normalise(a.username or input("Username (e.g. haziq): "))
    try:
        if a.reset:
            if not users.get_user(username):        # check before asking for a password
                raise users.AccountError(f"There is no account called '{username}'. "
                                         "Create it first: python scripts/10_create_user.py")
            users.reset_password(username, ask_password(username))
            print(f"✓ Password changed for '{username}'. Any open sessions were signed out.")
        else:
            name = a.name or input("Your name, shown on the dashboard (e.g. Haziq): ").strip() or username
            users.validate(username, "x" * users.MIN_PASSWORD)  # check the name before asking for a password
            if users.get_user(username):
                raise users.AccountError(f"An account called '{username}' already exists. "
                                         "Add --reset to change its password.")
            name = users.clean_name(name)
            user = users.create_user(username, ask_password(username), name)
            code = users.new_recovery_code(user.username)
            print(f"✓ Account created for {user.display_name} ({user.username}).")
            print(f"  Recovery code: {code}")
            print("  Save it somewhere safe: it resets your password if you forget it.")
            print("  It is shown only once.")
            print("  Start the server (python scripts/07_run_api.py) and sign in at http://localhost:8000")
    except users.AccountError as exc:
        print(f"✗ {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
