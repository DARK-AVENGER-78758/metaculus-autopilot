"""The market lane: watch Polymarket markets, forecast them, keep score, and guide the owner.

    uv run python markets.py                 look at the markets that are due, forecast, write alerts
    uv run python markets.py --dry-run       the same, but record and tell nothing
    uv run python markets.py --settle-check  compare outcomes read from Polymarket with known ones

It reads public data only. It has no account on Polymarket and cannot place, change or close
a bet: it tells the owner what it sees and what it would do, and the owner acts.

Everything personal lives in one private folder, which the workflow keeps in the owner's
private market-alerts repository:

    watch.txt      the owner's markets and bets (they edit this)
    ledger.jsonl   every forecast, with the market price at the time and, later, the outcome
    scorecard.md   how the bot has done on the markets that have resolved, and the fake-coin wallets
    daily.jsonl    one line a day: bets placed and closed, each wallet's coins, and how many markets to watch
    bets.jsonl     every practice trade the betting rules made with fake coins (see wallet.py)
    alerts/        what to tell the owner after a run; each file becomes a private issue
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import dotenv

dotenv.load_dotenv()

import autopilot
import bench
import hooks
import models
import tools
import wallet

logger = logging.getLogger(__name__)

PRIVATE = Path(os.getenv("PRIVATE_DIR") or "private")
AUTO_MARKETS = int(os.getenv("AUTO_MARKETS") or 6)  # busiest markets closing in 3 to 90 days, watched unasked
NEAR_MARKETS = int(os.getenv("NEAR_MARKETS") or 6)  # busiest markets closing within 3 days: they grade the bot quickly
PRICE_MOVE = float(os.getenv("PRICE_MOVE") or 0.1)  # a price change this large is worth telling the owner
BETS_A_DAY = int(os.getenv("BETS_A_DAY") or 10)  # the owner wants at least this many practice bets a day to judge by
MOST_NEAR = 30  # the dial below never asks for more near-term markets than this
URGENT = ("- Cash out", "- Cut the loss", "- Consider", "- Hold", "- Worth a look", "- The referee found")  # worth a message of their own
EDGE = 0.1  # the bot's view differs from the price by this much: worth saying, though not worth acting on
NEARLY_WON = 0.9  # at this price a winning bet has little left to gain, so locking it in is worth a thought
# The bot earns a say on one kind of market only from its own live record there: at least this
# many resolved markets, on which it was closer to the truth than the price by this clear a margin.
EARN_MARKETS, EARN_T = 40, 2.5
UNTESTED = "No watched market has resolved yet. In tests on past questions the market price was right more often than the bot."


def read_watch(text: str) -> tuple[list[tuple[str, dict]], list[str]]:
    """The owner's markets and bets from watch.txt, and a note for each line that could not be read.

    A line is a market link, optionally followed by a bet: `yes` or `no`, `bought=` the price
    paid, and optionally `target=` and `stop=`, the prices at which to be told to sell. Prices
    are those of the side held, written as 0.32, 32 or 32%.
    """
    entries, problems = [], []
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split("#")[0].split()
        if not parts:
            continue
        bet: dict = {}
        try:
            for part in parts[1:]:
                name, _, value = part.lower().partition("=")
                if name in ("yes", "no") and not value:
                    bet["side"] = name
                elif name in ("bought", "target", "stop"):
                    price = float(value.rstrip("%"))
                    bet[name] = price / 100 if price > 1 else price
                else:
                    raise ValueError(f"'{part}' is not yes, no, bought=, target= or stop=")
            if bet and not (bet.get("side") and 0 < bet.get("bought", 0) < 1):
                raise ValueError("a bet needs yes or no, and bought= with the price paid")
        except ValueError as problem:
            problems.append(f"Line {number} of watch.txt: {problem}. The market is watched without the bet.")
            bet = {}
        entries.append((parts[0], bet))
    return entries, problems


def watch_list() -> tuple[list[tuple[dict, dict]], list[str]]:
    """Every market to watch with the owner's bet on it, if any: their list, then the busiest markets."""
    path = PRIVATE / "watch.txt"
    entries, problems = read_watch(path.read_text(encoding="utf-8")) if path.exists() else ([], [])
    watch: dict[str, tuple[dict, dict]] = {}
    for link, bet in entries:
        try:
            rows = tools.polymarket(link)
        except Exception as error:  # one bad line must not stop the other markets
            problems.append(f"Could not read the market at {link} ({type(error).__name__}).")
            continue
        if bet and len(rows) != 1:
            problems.append(f"{link} has {len(rows)} open yes/no markets, so its bet was ignored. Link to the one market.")
            bet = {}
        for row in rows:
            watch[row["id"]] = (row, bet)
    outcomes = {row["id"]: row["outcome"] for row in read_ledger() if "outcome" in row}
    trades = _read("bets.jsonl")  # not lab.jsonl: the lab's markets need no forecast, and settle() follows them anyway
    held = {key: bought["url"] for name in wallet.WALLETS for key, bought in wallet.book(name, trades, outcomes)[1].items()}
    for key, link in held.items():  # a market with an open practice position is followed until it resolves
        if key not in watch:
            try:
                watch.update({row["id"]: (row, {}) for row in tools.polymarket(link) if row["id"] == key})
            except Exception:
                pass  # it is valued at cost until it can be read again
    try:
        for row in tools.busiest_markets(AUTO_MARKETS, 3, 90) + tools.busiest_markets(near_markets(), 0.5, 3):
            watch.setdefault(row["id"], (row, {}))
    except Exception as error:
        problems.append(f"Could not list the busiest markets this time ({type(error).__name__}).")
    return list(watch.values()), problems


def near_markets() -> int:
    """How many near-term markets to watch. The daily assessment turns this up when too few bets were placed."""
    days = _read("daily.jsonl")
    return days[-1].get("near", NEAR_MARKETS) if days else NEAR_MARKETS


def price_move(link: str, price: float, state: dict) -> list[str]:
    """A line for the owner if the price has moved far since they were last told."""
    told = state.get("price_told")
    moved = told is not None and abs(price - told) >= PRICE_MOVE
    if told is None or moved:
        state["price_told"] = price
    return [f"- Price moved from {told:.0%} to {price:.0%}: {link}"] if moved else []


def standing(graded: list[dict]) -> dict[str, dict]:
    """For each kind of market, how the bot has done against the price on the resolved ones.

    `earned` is true once the bot has clearly out-predicted the price on that kind. `t` is the
    usual paired test on squared errors: how many standard errors closer to the truth the bot
    was than the price. This is how the lane adapts: trust follows the record, kind by kind.
    """
    table = {}
    for kind in sorted({bench.kind(row["question"]) for row in graded}):
        part = [row for row in graded if bench.kind(row["question"]) == kind]
        closer = [(row["price"] - row["outcome"]) ** 2 - (row["forecast"] - row["outcome"]) ** 2 for row in part]
        spread = statistics.stdev(closer) if len(closer) > 1 else 0.0
        t = statistics.mean(closer) / (spread / len(closer) ** 0.5) if spread else 0.0
        table[kind] = {
            "markets": len(part), "bot": bench.score(part), "price": bench.score(part, "crowd"),
            "t": t, "earned": len(part) >= EARN_MARKETS and t >= EARN_T,
        }
    return table


def guidance(bet: dict, price: float, forecast: float | None, earned: bool = False) -> tuple[str, str]:
    """What the bot would do with a bet the owner holds: (kind of advice, the sentence).

    The owner's own target and stop come first, then a bet that is nearly won. The bot's own
    forecast is reported but not turned into "sell" unless it has `earned` a say on this kind
    of market (see standing). The default follows 279 resolved questions with a market price:
    the price was right 83% of the time when the two disagreed, and mixing any of the bot's
    forecast into the price made it less accurate.
    """
    yes = bet["side"] == "yes"
    mine = price if yes else 1 - price  # what the owner's side sells for now
    status = f"your {bet['side'].title()} bet bought at {bet['bought']:.0%} is now {mine:.0%} ({mine / bet['bought'] - 1:+.0%})"
    if bet.get("target") and mine >= bet["target"]:
        return "target", f"Cash out: {status}, at your target of {bet['target']:.0%}"
    if bet.get("stop") and mine <= bet["stop"]:
        return "stop", f"Cut the loss: {status}, at your stop of {bet['stop']:.0%}"
    if mine >= NEARLY_WON and mine > bet["bought"]:
        return "cash out", (
            f"Consider cashing out: {status}. Holding to the end can add at most {1 / mine - 1:+.0%}, "
            f"and the whole stake stays at risk"
        )
    if forecast is None:
        return "hold", f"Hold for now: {status}. The bot has not forecast this market yet"
    fair = forecast if yes else 1 - forecast  # the bot's chance that the owner's side wins
    if earned and fair <= mine - EDGE:
        return ("cash out" if mine > bet["bought"] else "cut"), (
            f"Consider {'cashing out' if mine > bet['bought'] else 'cutting the loss'}: {status}. The bot gives your "
            f"side {fair:.0%}, below the price, and on this kind of market it has out-predicted the price"
        )
    if abs(fair - mine) >= EDGE and not earned:
        return "hold", (
            f"Hold: {status}. The bot gives your side {fair:.0%}, but where bot and price have "
            f"disagreed the price has usually been right, so that is no reason to act"
        )
    return "hold", f"Hold: {status}, and the bot gives your side {fair:.0%}"


def _read(name: str) -> list[dict]:
    path = PRIVATE / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def read_ledger() -> list[dict]:
    return _read("ledger.jsonl")


def _trades() -> list[dict]:
    """Both practice trade logs, each trade marked with its kind of market (older trades were not stamped with it)."""
    trades = wallet.read_trades(PRIVATE)
    for trade in trades:
        if not trade.get("kind"):
            trade["kind"] = bench.kind(trade["question"])
    return trades


def practise(
    ledger: list[dict], listed: list[tuple[dict, dict]], settled_now: list[dict], at: str
) -> tuple[list[str], list[dict], dict, list[dict], list[str]]:
    """The fake-coin wallets' turn, as on a real account: settle, look at every position again, trade at live prices.

    Returns the lines for the owner, the new trades, each rule's standing, the open
    positions, and what the referee found wrong with the trade log (nothing, if it is clean).
    No real money or account is involved anywhere.
    """
    trades = _trades()
    outcomes = {row["id"]: row["outcome"] for row in ledger if "outcome" in row}
    just = {entry["id"] for entry in settled_now}
    before = {key: value for key, value in outcomes.items() if key not in just}
    proven = {name for name, row in wallet.standings(trades, outcomes, {}).items() if row["earned"]}
    lines = []
    for outcome in settled_now:  # what each rule still held when the market resolved
        results, link = [], ""
        for name in wallet.WALLETS:
            bought = wallet.book(name, trades, before)[1].get(outcome["id"])
            if bought:
                paid_out = bought["shares"] * (outcome["outcome"] if bought["side"] == "yes" else 1 - outcome["outcome"])
                results.append(f"{name} {'won' if paid_out > bought['coins'] else 'lost'} {abs(paid_out - bought['coins']):.0f}")
                link = f"[{bought['question']}]({bought['url']})"
        if results:
            lines.append(f"- Practice result (fake coins): {', '.join(results)}: {link}")
    opinion = {row["id"]: row["forecast"] for row in ledger if "forecast" in row}  # later rows overwrite: the bot's current view
    seen = _first_forecasts(ledger)
    live = {}
    for row, _ in listed:
        if row["id"] in opinion and row["id"] not in outcomes:
            try:  # the price now, not the one from the start of the run: forecasting can take an hour
                row = next(fresh for fresh in tools.polymarket(row["url"]) if fresh["id"] == row["id"])
            except Exception:
                pass
            live[row["id"]] = {
                **row, "forecast": opinion[row["id"]], "kind": bench.kind(row["question"]),
                "seen_price": seen[row["id"]]["price"],  # the price when the bot first forecast this market
            }
    new = wallet.trade(list(live.values()), trades, outcomes, at)
    if new:
        bought = sum(trade["action"] == "buy" for trade in new)
        lines.append(f"- Practice wallets (fake coins): {bought} bought and {len(new) - bought} sold this run. Every trade is in the scorecard.")
    lines += [
        f"- Worth a look: the rule \"{trade['rule']}\" has made coins in practice, and it has just bought "
        f"{trade['side'].title()} at {trade['price'] * 100:.0f}¢: [{trade['question']}]({trade['url']})"
        for trade in new
        if trade["action"] == "buy" and trade["rule"] in proven
    ]
    # Results noted before runs were stamped: the run began a few minutes before its results were written down.
    early = lambda row: (datetime.fromisoformat(row["settled_at"]) - timedelta(minutes=5)).isoformat()  # noqa: E731
    broken = wallet.audit(trades + new, outcomes, {row["id"]: row.get("run") or early(row) for row in ledger if "outcome" in row})
    if broken:
        lines.append(f"- The referee found {len(broken)} practice trades that broke the rules. They are listed in the scorecard.")
    return lines, new, wallet.standings(trades + new, outcomes, live), wallet.positions(trades + new, outcomes, live), broken


def _first_forecasts(ledger: list[dict]) -> dict[str, dict]:
    """Each market's first forecast: the fair one to grade, made when the bot knew least."""
    first: dict[str, dict] = {}
    for row in ledger:
        if "forecast" in row:
            first.setdefault(row["id"], row)
    return first


def settle(ledger: list[dict], at: str, held: set[str] = frozenset()) -> list[dict]:
    """An outcome record for each forecast or held market that has resolved since the last look.

    `run` is the stamp this run puts on its trades, so the referee can tell exactly which
    trades were made knowing the result. `held` adds the markets of open practice positions,
    such as the lab's, which the bot never forecast.
    """
    done = {row["id"] for row in ledger if "outcome" in row}
    found = []
    for key in dict.fromkeys([*_first_forecasts(ledger), *sorted(held)]):
        if key in done:
            continue
        try:
            outcome = tools.polymarket_outcome(key.removeprefix("polymarket-"))
        except Exception as error:
            logger.warning(f"Could not check whether {key} has resolved: {type(error).__name__}")
            continue
        if outcome is not None:
            found.append({"id": key, "outcome": outcome, "settled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run": at})
    return found


def _graded(ledger: list[dict]) -> list[dict]:
    outcomes = {row["id"]: row["outcome"] for row in ledger if "outcome" in row}
    return [
        {**row, "crowd": row["price"], "outcome": outcomes[key], "source": "polymarket"}
        for key, row in _first_forecasts(ledger).items()
        if key in outcomes
    ]


def record(ledger: list[dict]) -> str:
    """One sentence on how the bot has done on resolved markets, for the foot of every alert."""
    graded = _graded(ledger)
    if not graded:
        return UNTESTED
    bot, market = bench.score(graded), bench.score(graded, "crowd")
    return (
        f"The bot's record on the {len(graded)} watched markets that have resolved: "
        f"bot right {bot['accuracy']:.0%}, market price right {market['accuracy']:.0%}."
    )


def _lessons(learned: dict | None) -> list[str]:
    """What the self-trained wallet currently believes, one line for each kind of market."""
    return [
        f"- **{kind} markets:** follows \"{lesson['rule']}\" ({lesson['bets']} closed bets, {lesson['gain']:+.0%} a bet)."
        if lesson["follow"]
        else f"- **{kind} markets:** does not bet. The best rule so far, \"{lesson['rule']}\", has made {lesson['gain']:+.0%} a bet over {lesson['bets']} bets."
        if lesson["rule"]
        else f"- **{kind} markets:** still learning. No rule has {wallet.LEARN_BETS} closed bets here yet (most so far: {lesson['bets']})."
        for kind, lesson in sorted((learned or {}).items())
    ] or ["- Nothing yet: no practice bet has closed since the wallets last started."]


def _trader(trusted: dict[str, str]) -> str:
    """What the stand-alone Trader wallet bets with now, from `wallet.plan`."""
    if not trusted:
        return (f"**{wallet.TRADER}:** keeps its coins. No rule has a proven record yet ({wallet.EARN_BETS}+ closed bets, a margin of "
                f"{wallet.TRADER_T:.0f}+, ahead in both halves), so betting would only pay fees on luck.")
    return f"**{wallet.TRADER}:** bets " + "; ".join(
        f"with \"{rule}\" on {'every kind of market' if kind == '*' else kind + ' markets'}" for kind, rule in sorted(trusted.items())
    ) + ", the only proven records. Elsewhere it keeps its coins."


def closed_on(day: str, trades: list[dict], ledger: list[dict]) -> list[tuple[str, float]]:
    """Every practice bet that closed on a day, by sale or because its market resolved: (wallet, gain per coin staked)."""
    settled = {row["id"]: ((row.get("run") or row["settled_at"])[:10], row["outcome"]) for row in ledger if "outcome" in row}
    closed = []
    for name in wallet.WALLETS:
        held: dict[str, dict] = {}
        for trade in trades:
            if trade["rule"] != name:
                continue
            if trade["action"] == "buy":
                held[trade["id"]] = trade
            else:
                bought = held.pop(trade["id"])
                if trade["at"][:10] == day:
                    closed.append((name, trade["coins"] / bought["coins"] - 1))
        for key, bought in held.items():
            if key in settled and settled[key][0] == day:
                outcome = settled[key][1]
                closed.append((name, bought["shares"] * (outcome if bought["side"] == "yes" else 1 - outcome) / bought["coins"] - 1))
    return closed


def assess(now: datetime, ledger: list[dict], trades: list[dict], wallets: dict, learned: dict, broken: list[str]) -> tuple[dict, str | None] | None:
    """Once a day, judge the day before. Returns that day's record and the report for the owner.

    None means yesterday is already assessed. The very first call only notes a starting
    point (no report), so each wallet's change over a day can be measured from then on. The
    record also carries the dial: when fewer than BETS_A_DAY bets were placed, the bot is
    told to watch more near-term markets from now on.
    """
    days = _read("daily.jsonl")
    day = (now - timedelta(days=1)).strftime("%Y-%m-%d")
    if days and days[-1]["date"] >= day:
        return None
    coins = {name: round(row["coins"], 2) for name, row in wallets.items()}
    if not days:
        return {"date": day, "start": True, "bets": 0, "closed": 0, "coins": coins, "near": NEAR_MARKETS}, None
    bought = [trade for trade in trades if trade["action"] == "buy" and trade["at"][:10] == day]
    closed = closed_on(day, trades, ledger)
    near = days[-1].get("near", NEAR_MARKETS)
    wanted = min(MOST_NEAR, near + 4) if len(bought) < BETS_A_DAY else max(NEAR_MARKETS, near - 2) if len(bought) > 8 * BETS_A_DAY else near
    before = days[-1]["coins"]
    settled_that_day = {row["id"] for row in ledger if "outcome" in row and (row.get("run") or row["settled_at"])[:10] == day}
    graded = [row for row in _graded(ledger) if row["id"] in settled_that_day]
    ahead = sorted((name for name in wallets if coins[name] > wallet.START), key=lambda name: -coins[name])
    # A profit worth the name: up by more than 1%, on enough closed bets to mean something. A coin or two up on
    # open bets is only how their prices happen to stand today.
    solid = [name for name in ahead if coins[name] > 1.01 * wallet.START and wallets[name]["closed"] >= wallet.LEARN_BETS]
    best = max(coins, key=coins.get)
    lines = [
        f"# Daily assessment: {day}", "",
        f"**Bets placed: {len(bought)}.** The target is at least {BETS_A_DAY} a day"
        + (". Met." if len(bought) >= BETS_A_DAY else f". Missed, so the bot now watches {wanted} near-term markets instead of {near}."),
        f"**Bets closed: {len(closed)}**, of which {sum(gain > 0 for _, gain in closed)} made coins"
        + (f" (on average {sum(gain for _, gain in closed) / len(closed):+.0%} a bet)." if closed else "."),
        "**Profit: "
        + (
            f"{len(solid)} of {len(wallets)} wallets are in profit:** " + ", ".join(f"{name} {coins[name]:,.0f}" for name in solid)
            + f". (In profit means more than 1% above {wallet.START:,.0f} coins, on at least {wallet.LEARN_BETS} closed bets.)"
            if solid
            else f"none yet.** {len(ahead)} of {len(wallets)} wallets stand a little above {wallet.START:,.0f} coins ("
            + ", ".join(f"{name} {coins[name]:,.0f}" for name in ahead)
            + f"), but by under 1% or on fewer than {wallet.LEARN_BETS} closed bets, which is too little to call a profit."
            if ahead
            else f"no wallet is above its {wallet.START:,.0f} starting coins.** The closest is {best} at {coins[best]:,.0f}."
        ),
        "",
        "| Wallet | Coins now | Change over the day | Bets that day | Closed that day | All closed bets | Gain a bet | Course to the goal |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {coins[name]:,.0f} | {coins[name] - before[name]:+,.0f} | "
        if name in before
        else f"| {name} | {coins[name]:,.0f} | new | "
        for name in wallets
    ]
    for position, (name, row) in enumerate(wallets.items(), len(lines) - len(wallets)):
        lines[position] += (
            f"{sum(trade['rule'] == name for trade in bought)} | {sum(wallet_name == name for wallet_name, _ in closed)} | "
            f"{row['closed']} | {row['per_bet']:+.0%} | {wallet.course(row)} |"
        )
    if graded:
        bot, price = bench.score(graded), bench.score(graded, "crowd")
        lines += ["", f"**Forecasts:** {len(graded)} watched markets resolved. The bot was right on {bot['accuracy']:.0%}, the market price on {price['accuracy']:.0%}."]
    lines += ["", "**What the bot has taught itself** (which rule the self-trained wallet follows on each kind of market):", *_lessons(learned)]
    lines += ["", _trader(wallet.plan(trades, {row["id"]: row["outcome"] for row in ledger if "outcome" in row}))]
    lines += ["", f"**Referee:** {len(trades)} practice trades replayed, " + (f"{len(broken)} broke a rule (listed in the scorecard)." if broken else "none broke a rule.")]
    lines += ["", record(ledger), "No real money is involved. The full scorecard is in `scorecard.md`."]
    return {"date": day, "bets": len(bought), "closed": len(closed), "coins": coins, "near": wanted}, "\n".join(lines) + "\n"


def scorecard(
    ledger: list[dict], problems: list[str], wallets: dict | None = None, held: list[dict] = (), trades: list[dict] = (),
    broken: list[str] = (), checked: int = 0, learned: dict | None = None, trusted: dict | None = None,
) -> str:
    graded, first = _graded(ledger), _first_forecasts(ledger)
    settled = {row["id"] for row in graded}
    lines = ["# Scorecard", "", f"Markets forecast: {len(first)}. Resolved: {len(graded)}.", "", record(ledger)]
    if graded:
        bot, market, bets = bench.score(graded), bench.score(graded, "crowd"), bench.paper(graded)
        lines += [
            "",
            "| | Right | Brier (lower is better) |", "|---|---|---|",
            f"| Bot | {bot['accuracy']:.0%} | {bot['brier']:.3f} |",
            f"| Market price when the bot forecast | {market['accuracy']:.0%} | {market['brier']:.3f} |",
            "",
            f"Paper bets (one unit on the bot's side wherever it differed from the price by 5 points or more): "
            f"{bets['bets']} bets, {bets['won']} won, {bets['return']:+.0%} on the money staked.",
            "", "## By kind of market", "",
            f"The bot earns a say on a kind after {EARN_MARKETS} resolved markets there, if it was clearly closer to the "
            f"truth than the price (a margin of {EARN_T} or more). Until then its view is shown but not acted on.",
            "",
            "| Kind | Resolved | Bot right | Price right | Bot Brier | Price Brier | Margin | Earned a say |", "|---|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {kind} | {row['markets']} | {row['bot']['accuracy']:.0%} | {row['price']['accuracy']:.0%} | "
            f"{row['bot']['brier']:.3f} | {row['price']['brier']:.3f} | {row['t']:+.1f} | {'yes' if row['earned'] else 'no'} |"
            for kind, row in standing(graded).items()
        ]
        lines += ["", "## Resolved", ""]
        lines += [
            f"- {'Yes' if row['outcome'] else 'No'}: bot {row['forecast']:.0%}, market {row['price']:.0%}. [{row['question']}]({row['url']})"
            for row in graded
        ]
    if wallets:
        lines += [
            "", "## Practice betting with fake coins", "",
            f"Each betting rule started with {wallet.START:,.0f} fake coins and trades by itself, {wallet.STAKE:.0%} of its spare "
            f"coins a bet, on markets closing within {wallet.MAX_DAYS} days. It buys at the live asking price, sells at the live bid, "
            f"and pays each market's real Polymarket fee both ways. It looks at every position again on each run. A share pays 1 coin "
            f"if its side wins and nothing if it loses. No real money is involved. A rule earns a say after {wallet.EARN_BETS} closed bets if its gain per "
            f"bet is clearly above zero (a margin of {wallet.EARN_T} or more); its new bets are then pointed out to you.",
            "",
            f"**Goal: turn {wallet.START:,.0f} coins into {wallet.GOAL:,.0f} by winning bets, and in no other way.** The rules are fixed, "
            f"a stake is always {wallet.STAKE:.0%}, and a wallet that gets there stops opening new bets. \"{wallet.LEARNER}\" is a "
            f"fifth wallet that copies whichever of the four rules has made the most per bet, once one has {wallet.LEARN_BETS} closed bets and is ahead.",
            "",
            f"**Referee:** {checked} practice trades replayed, "
            + (f"{len(broken)} broke a rule:" if broken else "none broke a rule. Each was bought at the live asking price or sold at the live "
               "bid, within the stake limit, before its market's result was known, and every wallet's coins add up."),
            *[f"- {problem}" for problem in broken],
            "",
            "| Rule | Open | Closed | Won | Gain per coin staked | Margin | Spare coins | Total with open bets | Course to the goal | Earned a say |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {name} | {row['open']} | {row['closed']} | {row['won']} | {row['per_bet']:+.0%} | {row['t']:+.1f} | "
            f"{row['spare']:,.0f} | {row['coins']:,.0f} | {wallet.course(row)} | {'yes' if row['earned'] else 'no'} |"
            for name, row in wallets.items()
        ]
        lines += [
            "", "### What the bot has taught itself", "",
            f"The \"{wallet.SELF}\" wallet works this out again on every run, from every closed practice bet, with nobody choosing for it. "
            f"For each kind of market it follows the rule that has made the most a bet there, once that rule has {wallet.LEARN_BETS} "
            f"closed bets on the kind and is ahead. Where no rule has made coins, it does not bet.",
            "",
        ]
        lines += _lessons(learned)
        lines += ["", _trader(trusted or {})]
        lines += ["", (
            f"**The lab** ({', '.join(wallet.LAB)}): wallets that bet without the bot's forecast, every three minutes in the "
            "fast lane. Arbitrage buys only sets sure to pay more than they cost after fees, as many shares as the order book "
            "holds. The market maker's orders count as filled only when the market traded through their price. The price and "
            "weather models bet where Coinbase volatility or weather-model runs give a side 8 points more than its price. "
            "See lab.py."
        )]
        cents = lambda price: "not quoted" if price is None else f"{price * 100:.0f}¢"  # noqa: E731
        if held:
            lines += ["", "### Open practice positions", "", "| Rule | Side | Paid | Sells for now | Gain | Market |", "|---|---|---|---|---|---|"]
            lines += [
                f"| {row['rule']} | {row['side'].title()} | {cents(row['price'])} | {cents(row['now'])} | {row['gain']:+.0%} | "
                f"[{row['question']}]({row['url']}) |"
                for row in held
            ]
        if trades:
            lines += ["", "### Latest practice trades", ""]
            lines += [
                f"- {trade['at'][:16].replace('T', ' ')}: {trade['rule']} {'bought' if trade['action'] == 'buy' else 'sold'} "
                f"{trade['shares']:.0f} {trade['side'].title()} at {cents(trade['price'])} for {trade['coins']:.0f} coins "
                f"({'bot ' + format(trade['forecast'], '.0%') + ', ' if 'forecast' in trade else ''}bid {cents(trade['bid'])}, ask {cents(trade['ask'])}, fee {trade.get('fee', 0):.2f}). "
                f"[{trade['question']}]({trade['url']})"
                for trade in reversed(trades)
            ]
    lines += ["", "## Still open", ""]
    lines += [
        f"- Bot {row['forecast']:.0%}, market then {row['price']:.0%}, closes {row['closes'][:10]}. [{row['question']}]({row['url']})"
        for key, row in first.items()
        if key not in settled
    ]
    if problems:
        lines += ["", "## Problems", ""] + [f"- {problem}" for problem in problems]
    return "\n".join(lines) + "\n"


def watch(bot: autopilot.Autopilot, tell: bool) -> tuple[list, list[str]]:
    """One pass over the watched markets. Returns the questions and the public summary lines."""
    listed, problems = watch_list()
    questions = [autopilot.as_question(row) for row, _ in listed]
    reports, summary = asyncio.run(autopilot.run(bot, questions, one_shot=False, record=tell))
    made = {autopilot._key(report.question): report.prediction for report in reports if not isinstance(report, BaseException)}
    ledger, now = read_ledger(), datetime.now(timezone.utc)
    table = standing(_graded(ledger))
    fresh, private = [], []
    for (row, bet), question in zip(listed, questions):
        key, link = autopilot._key(question), f"[{row['question']}]({row['url']})"
        earned = table.get(bench.kind(row["question"]), {}).get("earned", False)
        if key in made:
            fresh.append({
                "id": row["id"], "question": row["question"], "url": row["url"], "at": now.isoformat(timespec="seconds"),
                "forecast": made[key], "price": row["price"], "closes": row["market_info_close_datetime"],
                "saw_price": autopilot.ANCHOR,
            })
        state = hooks.load_state(key)
        summary += price_move(link, row["price"], state)
        if bet:  # the owner's bets never reach the public summary
            latest = next((entry["forecast"] for entry in reversed(ledger + fresh) if entry["id"] == row["id"] and "forecast" in entry), None)
            kind, advice = guidance(bet, row["price"], latest, earned)
            if kind != state.get("advice"):
                state["advice"] = kind
                private.append(f"- {advice}: {link}")
        if tell:
            hooks.save_state(key, state)
    first = _first_forecasts(ledger + fresh)
    known = {row["id"]: row["outcome"] for row in ledger if "outcome" in row}
    log = _trades()
    open_markets = {wallet.market_of(key) for name in wallet.WALLETS for key in wallet.book(name, log, known)[1]}
    settled_now = settle(ledger + fresh, now.isoformat(timespec="seconds"), open_markets)
    for outcome in settled_now:
        fresh.append(outcome)
        if outcome["id"] not in first:
            continue  # a lab market: nothing forecast to report
        row = first[outcome["id"]]
        private.append(
            f"- Resolved {'Yes' if outcome['outcome'] else 'No'}: [{row['question']}]({row['url']}). "
            f"The bot said {row['forecast']:.0%}, the market {row['price']:.0%}"
        )
    ledger += fresh
    practice, new_trades, wallets, held, broken = practise(ledger, listed, settled_now, now.isoformat(timespec="seconds"))
    # A run sends its own message only for something the owner may act on. The rest waits for the daily assessment.
    alerts = [line for line in private + practice if line.startswith(URGENT)]
    if tell:
        (PRIVATE / "alerts").mkdir(parents=True, exist_ok=True)
        for name, entries in (("ledger.jsonl", fresh), ("bets.jsonl", new_trades)):
            with open(PRIVATE / name, "a", encoding="utf-8") as out:
                out.writelines(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)
        log = _trades()
        outcomes = {row["id"]: row["outcome"] for row in ledger if "outcome" in row}
        learned = wallet.lessons(log, outcomes)
        (PRIVATE / "scorecard.md").write_text(
            scorecard(ledger, problems, wallets, held, log[-20:], broken, len(log), learned, wallet.plan(log, outcomes)), encoding="utf-8"
        )
        judged = assess(now, ledger, log, wallets, learned, broken)
        if judged:
            with open(PRIVATE / "daily.jsonl", "a", encoding="utf-8") as out:
                out.write(json.dumps(judged[0]) + "\n")
            if judged[1]:
                (PRIVATE / "alerts" / f"daily-{judged[0]['date']}.md").write_text(judged[1], encoding="utf-8")
        if alerts:
            coins = ", ".join(f"{name} {row['coins']:,.0f}" for name, row in wallets.items())
            foot = ["", record(ledger), f"Fake-coin wallets (each started with {wallet.START:,.0f}): {coins}. Goal: {wallet.GOAL:,.0f}."]
            (PRIVATE / "alerts" / f"{now:%Y%m%dT%H%M%SZ}.md").write_text("\n".join(alerts + foot) + "\n", encoding="utf-8")
    return questions, summary


def settle_check(count: int = 25) -> str:
    """Read outcomes from Polymarket for questions whose outcome is known, and count the agreement."""
    rows = [row for row in bench.exam() if row["source"] == "polymarket"][:count]
    agree, lines = 0, []
    for row in rows:
        slug = urlparse(row["url"]).path.rstrip("/").split("/")[-1]
        try:
            read = tools.polymarket_outcome(slug)
        except Exception as error:
            read = type(error).__name__
        agree += read == row["outcome"]
        if read != row["outcome"]:
            lines.append(f"- read {read}, known {row['outcome']}: {row['question'][:90]}")
    # What Polymarket publishes about the cost and depth of a trade, to see how close the practice account can get.
    try:
        listing = f"{tools.GAMMA}/markets?closed=false&active=true&order=volume24hr&ascending=false&limit=1"
        raw = json.loads(tools.fetch(listing, 2_000_000)[1])[0]
        wanted = ("fee", "tick", "minimum", "minsize", "spread", "rewards", "negrisk", "accepting")
        lines.append("\nFields on a market that bear on the cost of a trade:")
        lines += [f"- {key}: {str(raw[key])[:80]}" for key in sorted(raw) if any(word in key.lower() for word in wanted)]
        token = tools._listed(raw.get("clobTokenIds"))[0]
        book = json.loads(tools.fetch(f"https://clob.polymarket.com/book?token_id={token}", 2_000_000)[1])
        best = lambda side, pick: pick(float(level["price"]) for level in book[side]) if book.get(side) else None  # noqa: E731
        depth = lambda side: sum(float(level["size"]) for level in book.get(side) or [])  # noqa: E731
        lines.append(
            f"- order book: {len(book.get('bids') or [])} bid levels (best {best('bids', max)}, {depth('bids'):,.0f} shares), "
            f"{len(book.get('asks') or [])} ask levels (best {best('asks', min)}, {depth('asks'):,.0f} shares); "
            f"other fields: {sorted(key for key in book if key not in ('bids', 'asks'))}"
        )
    except Exception as error:
        lines.append(f"\nCould not read the fee and order-book details: {type(error).__name__}: {str(error)[:120]}")
    lines.append("\nLive quotes on the busiest markets (the practice wallets trade at these):")
    lines += [
        f"- bid {row['bid']}, ask {row['ask']}, shown price {row['price']}, liquidity {row['liquidity']}: {row['question'][:70]}"
        for row in tools.busiest_markets(4)
    ]
    return "\n".join([f"### Settle check: outcomes read from Polymarket match the known ones on {agree} of {len(rows)} resolved questions"] + lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="forecast, but record and tell nothing")
    parser.add_argument("--settle-check", action="store_true", help="only compare outcomes read from Polymarket with known ones")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    if args.settle_check:
        text = settle_check()
        print(text)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as page:
                page.write(text + "\n")
        return
    roster = models.FORECAST_MODELS + models.UTILITY_MODELS
    if any(name.startswith("nvidia_nim/") for name in roster) and not os.getenv("NVIDIA_NIM_API_KEY"):
        sys.exit("NVIDIA_NIM_API_KEY is missing. Get a free key at https://build.nvidia.com and put it in .env")
    bot = autopilot.Autopilot(
        research_reports_per_question=1,
        predictions_per_research_report=autopilot.SAMPLES,
        publish_reports_to_metaculus=False,  # there is nowhere to post: this lane only reads and tells
        skip_previously_forecasted_questions=False,
        enable_summarize_research=False,
        extra_metadata_in_explanation=True,
    )
    questions, summary = watch(bot, tell=not args.dry_run)
    autopilot.finish(bot, "market watch", questions, summary)


if __name__ == "__main__":
    main()
