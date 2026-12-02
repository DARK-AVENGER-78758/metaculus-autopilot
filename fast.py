"""The fast lane: the lab wallets' turn every few minutes (see lab.py).

    uv run python fast.py           passes every FAST_SECONDS for FAST_MINUTES, syncing the private folder with git
    uv run python fast.py --once    one pass that records nothing, to look by hand

It reads public data only and places no real order anywhere. It writes only lab.jsonl and
orders.json in the private folder, so it never collides with the main lane (markets.py), which
writes the other files there.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lab
import wallet

PRIVATE = Path(os.getenv("PRIVATE_DIR") or "private")
EVERY = int(os.getenv("FAST_SECONDS") or 180)
MINUTES = float(os.getenv("FAST_MINUTES") or 320)
SLOW_EVERY = 10  # the models run every tenth pass, about every half hour: their inputs change by the hour
logger = logging.getLogger(__name__)


def git(*args: str) -> None:
    subprocess.run(["git", "-C", str(PRIVATE), *args], check=True, capture_output=True, text=True)


def save() -> None:
    """Commit this lane's two files and push, replaying the commit on top of whatever the main lane pushed meanwhile."""
    git("add", "lab.jsonl", "orders.json")
    if subprocess.run(["git", "-C", str(PRIVATE), "diff", "--cached", "--quiet"]).returncode == 0:
        return
    git("commit", "-q", "-m", "Fast lane")
    for attempt in range(4):
        try:
            git("pull", "-q", "--rebase")
            git("push", "-q")
            return
        except subprocess.CalledProcessError as error:
            logger.warning(f"push failed ({error.stderr.strip()[:200]}), trying again")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("could not push the fast lane's results")


def one_pass(slow: bool, record: bool) -> list[str]:
    ledger_path = PRIVATE / "ledger.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()] if ledger_path.exists() else []
    outcomes = {row["id"]: row["outcome"] for row in ledger if "outcome" in row}
    orders_path = PRIVATE / "orders.json"
    orders = json.loads(orders_path.read_text(encoding="utf-8")) if orders_path.exists() else {}
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new, orders, notes = lab.run(wallet.read_trades(PRIVATE), outcomes, orders, at, slow)
    if record:
        with open(PRIVATE / "lab.jsonl", "a", encoding="utf-8") as out:
            out.writelines(json.dumps(trade, ensure_ascii=False) + "\n" for trade in new)
        orders_path.write_text(json.dumps(orders, indent=0), encoding="utf-8")
    return [f"{at} {note}" for note in notes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="one pass, models included, recording nothing")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if args.once:
        print("\n".join(one_pass(slow=True, record=False)))
        return
    (PRIVATE / "lab.jsonl").touch()
    deadline, passes = time.time() + MINUTES * 60, 0
    while time.time() < deadline:
        started = time.time()
        try:
            git("pull", "-q", "--rebase")  # the main lane's latest outcomes and trades
            print("\n".join(one_pass(slow=passes % SLOW_EVERY == 0, record=True)), flush=True)
            save()
        except Exception as error:  # one bad pass (a feed down, a push race) must not end the lane
            logger.warning(f"pass {passes} failed: {type(error).__name__}: {str(error)[:300]}")
        passes += 1
        time.sleep(max(5.0, EVERY - (time.time() - started)))


if __name__ == "__main__":
    main()
