#!/usr/bin/env python3
"""Run Endgame as a Lichess bot through lichess-bot (https://github.com/lichess-bot-devs/lichess-bot).

    python lichess/bot.py setup      # build the engine, fetch lichess-bot, install it, write config.yml
    python lichess/bot.py upgrade    # turn the Lichess account into a BOT account (one-time, permanent)
    python lichess/bot.py run        # connect and play; extra arguments go to lichess-bot (e.g. -v)

The API token is read from the LICHESS_BOT_TOKEN environment variable and is never written to disk.
Works on Linux, macOS and Windows; needs git, cargo and Python 3.11+.
"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LB_DIR = HERE / "lichess-bot"
VENV = HERE / ".venv"
CONFIG = HERE / "config.yml"
TEMPLATE = HERE / "config.template.yml"
LB_REPO = "https://github.com/lichess-bot-devs/lichess-bot.git"
WINDOWS = os.name == "nt"
ENGINE_NAME = "endgame.exe" if WINDOWS else "endgame"
ENGINE_DIR = ROOT / "target" / "release"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")


def sh(*cmd, cwd=None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def setup() -> None:
    if sys.version_info < (3, 11):
        sys.exit("lichess-bot needs Python 3.11 or newer.")
    sh("cargo", "build", "--release", cwd=ROOT)

    if (LB_DIR / ".git").exists():
        sh("git", "pull", "--ff-only", cwd=LB_DIR)
    else:
        sh("git", "clone", "--depth", "1", LB_REPO, LB_DIR)

    if not venv_python().exists():
        sh(sys.executable, "-m", "venv", VENV)
    sh(venv_python(), "-m", "pip", "install", "--quiet", "--upgrade", "pip")
    sh(venv_python(), "-m", "pip", "install", "--quiet", "-r", LB_DIR / "requirements.txt")

    if CONFIG.exists():
        print(f"Kept your existing {CONFIG.relative_to(ROOT)} (delete it to regenerate from the template).")
    else:
        text = TEMPLATE.read_text(encoding="utf-8")
        # Forward slashes work on every OS and need no escaping in YAML.
        text = text.replace("__ENGINE_DIR__", ENGINE_DIR.as_posix()).replace("__ENGINE_NAME__", ENGINE_NAME)
        CONFIG.write_text(text, encoding="utf-8")
        print(f"Wrote {CONFIG.relative_to(ROOT)}.")
    print("\nSetup done. Next: set LICHESS_BOT_TOKEN, then `python lichess/bot.py upgrade` (once) and `run`.")


def lichess_bot(extra: list[str]) -> None:
    if not venv_python().exists() or not CONFIG.exists():
        sys.exit("Run `python lichess/bot.py setup` first.")
    if not os.environ.get("LICHESS_BOT_TOKEN"):
        sys.exit("Set the LICHESS_BOT_TOKEN environment variable to your bot account's API token\n"
                 "(create one at https://lichess.org/account/oauth/token/create with the bot:play scope).")
    if not (ENGINE_DIR / ENGINE_NAME).exists():
        sh("cargo", "build", "--release", cwd=ROOT)
    # lichess-bot resolves relative paths (PGN folder, logs) from its own directory.
    cmd = [str(venv_python()), "lichess-bot.py", "--config", str(CONFIG), *extra]
    if sys.platform == "darwin":
        cmd = ["caffeinate", "-i", *cmd]  # keep the Mac from sleeping while the bot is online
    try:
        sys.exit(subprocess.run(cmd, cwd=LB_DIR).returncode)
    except KeyboardInterrupt:
        pass


def upgrade() -> None:
    print("This turns the Lichess account that owns LICHESS_BOT_TOKEN into a BOT account.\n"
          "It is permanent, and only works on an account that has never played a game.\n"
          "Use a new account made for the bot, not your personal one.")
    if input("Type 'yes' to continue: ").strip().lower() != "yes":
        sys.exit("Cancelled.")
    lichess_bot(["-u"])


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("setup", "upgrade", "run"):
        sys.exit(__doc__)
    command, extra = sys.argv[1], sys.argv[2:]
    if command == "setup":
        setup()
    elif command == "upgrade":
        upgrade()
    else:
        lichess_bot(extra)


if __name__ == "__main__":
    main()
