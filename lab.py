"""The lab: fake-coin wallets that bet on what code can work out, without the bot's forecast.

Each wallet started with wallet.START coins on 2026-12-02 and follows the practice account's rules:
a stake is at most wallet.STAKE of its spare coins, prices are the live order book, and every
trade pays (or, for a resting order, earns) the market's published fee.

- Arbitrage buys a set of shares that pays at least 1 coin a share whatever happens, when the set
  costs less than that after fees, and only as many shares as the order book offers at those
  prices. Two kinds of set exist: the No side of every outcome of a multi-outcome market (at most
  one outcome can win, so all the Nos but one pay), and two rungs of a price ladder ("Bitcoin
  reaches $90k" Yes with "reaches $100k" No pays at least 1, since the second cannot happen
  without the first).
- Market maker posts buy orders one tick inside the spread on both sides of a market instead of
  paying the asking price. An order counts as filled only when Polymarket's public trades (or
  its order book) show the market trading through the order's price after it was posted, so a
  place in the queue never matters. Resting orders pay no fee and earn the maker rebate.
  Liquidity rewards are not counted: whether an order would qualify cannot be checked.
- Price model prices crypto threshold markets from the coin's own volatility over the last
  twelve days (Coinbase's public prices).
- Weather model prices daily highest-temperature markets from about 80 weather-model runs
  (Open-Meteo's free ensemble forecasts) for the station the market settles on.

Every wallet holds what it buys until the market resolves. They run in the fast lane (fast.py)
every few minutes; trades go to lab.jsonl and resting orders to orders.json in the private
folder. The main lane settles their markets and scores them with everything else, and the
Trader follows one of them once its record is proven (wallet.plan).
"""

from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime, timedelta, timezone

import requests

import tools
import wallet

PAGES = 5  # pages of 100 events, busiest first
ARB_EDGE = 0.01  # a set must cost at least this share less than it is sure to pay, after fees
MODEL_EDGE = 0.08  # a model must give the side bought this much more than its price
MAKER_MARKETS = 10  # markets the market maker quotes at once
MAKER_TICKS = 3  # the spread must be at least this many ticks, so both orders sit inside it with a margin
ARB, MAKER, PRICE, WEATHER = wallet.LAB
KIND = {ARB: "arbitrage", MAKER: "making", PRICE: "price", WEATHER: "weather"}
CLOB = "https://clob.polymarket.com"
TRADES = "https://data-api.polymarket.com/v2/trades"
COINS = {"bitcoin": "BTC-USD", "btc": "BTC-USD", "ethereum": "ETH-USD", "eth": "ETH-USD", "solana": "SOL-USD", "xrp": "XRP-USD"}
# Where the temperature is measured (airport stations by their ICAO code, as the markets name them).
STATIONS = {
    "RKSI": (37.4602, 126.4407), "ZSPD": (31.1443, 121.8083), "RJTT": (35.5494, 139.7798), "SAEZ": (-34.8222, -58.5358),
    "KLGA": (40.7769, -73.8740), "LFPG": (49.0097, 2.5479), "EGLC": (51.5053, 0.0553), "EGLL": (51.4700, -0.4543),
    "KORD": (41.9742, -87.9073), "KMIA": (25.7959, -80.2870), "KATL": (33.6407, -84.4277), "KDFW": (32.8998, -97.0403),
    "KSEA": (47.4502, -122.3088), "CYYZ": (43.6777, -79.6248), "NZWN": (-41.3272, 174.8053), "VHHH": (22.3080, 113.9185),
    "HKO": (22.3022, 114.1742), "WSSS": (1.3644, 103.9915), "RCTP": (25.0797, 121.2342), "ZBAA": (40.0799, 116.6031),
    "EDDM": (48.3538, 11.7861), "LTFM": (41.2753, 28.7519), "VILK": (26.7606, 80.8893), "SBGR": (-23.4356, -46.4731),
}
NORMAL = statistics.NormalDist()


def _get(url: str) -> object:
    return json.loads(tools.fetch(url, 20_000_000)[1])


def _days(market: dict, now: datetime) -> float | None:
    try:
        return (datetime.fromisoformat(market["market_info_close_datetime"]) - now).total_seconds() / 86400
    except (KeyError, TypeError, ValueError):
        return None


def _event(raw: dict) -> dict:
    return {
        "slug": raw.get("slug"), "title": raw.get("title") or "", "description": raw.get("description") or "",
        "neg_risk": bool(raw.get("negRisk")), "augmented": bool(raw.get("negRiskAugmented")),
        "end": raw.get("endDate") or "", "markets": tools._market_rows(raw.get("markets") or []),
        "listed": sum(not market.get("closed") for market in raw.get("markets") or []),
    }


def snapshot(now: datetime) -> list[dict]:
    """The busiest open events that close within wallet.MAX_DAYS, each with its open yes/no markets."""
    latest = now + timedelta(days=wallet.MAX_DAYS)
    events, seen = [], set()
    for offset in range(0, PAGES * 100, 100):
        page = _get(
            f"{tools.GAMMA}/events?closed=false&active=true&limit=100&offset={offset}&order=volume24hr&ascending=false"
            f"&end_date_min={now:%Y-%m-%dT%H:%M:%SZ}&end_date_max={latest:%Y-%m-%dT%H:%M:%SZ}"
        )
        for raw in page or []:
            if raw.get("slug") not in seen:
                seen.add(raw.get("slug"))
                events.append(_event(raw))
        if len(page or []) < 100:
            break
    return events


def weather_events(now: datetime) -> list[dict]:
    """Open daily highest-temperature events."""
    found = _get(f"{tools.GAMMA}/public-search?q=highest%20temperature&limit_per_type=50&events_status=active")
    slugs = [event["slug"] for event in (found or {}).get("events") or [] if not event.get("closed") and "temperature" in event.get("title", "").lower()]
    events = []
    for slug in slugs:
        try:
            events += [_event(raw) for raw in _get(f"{tools.GAMMA}/events?slug={slug}") or []]
        except Exception:
            continue  # one unreadable event must not stop the others
    return events


# ---------- buying, as on a real account ----------


def _buy(name: str, market: dict, side: str, price: float, shares: float, at: str, bid: float, ask: float, **extra) -> dict:
    paid = round(shares * wallet.fee(market, price), 4)
    return {
        "rule": name, "id": market["id"], "question": market["question"], "url": market["url"], "at": at, "action": "buy",
        "side": side, "price": price, "shares": shares, "fee": paid, "coins": round(shares * price + paid, 2), "bid": bid, "ask": ask,
        "rules": wallet.RULES_VERSION, "fee_rate": market.get("fee_rate") or 0.0, "fee_exponent": market.get("fee_exponent") or 1.0,
        "kind": KIND.get(name, "lab"), "closes": market.get("market_info_close_datetime"), **extra,
    }


def _open_bets(held: dict) -> int:
    return len({bought.get("set") or wallet.market_of(key) for key, bought in held.items()})


def _can_open(market: dict, held: dict, now: datetime) -> bool:
    days = _days(market, now)
    return days is not None and 0 < days <= wallet.MAX_DAYS and market["id"] not in held and _open_bets(held) < wallet.MAX_OPEN


def model_bets(name: str, priced: list[tuple[dict, float]], coins: float, held: dict, at: str, now: datetime) -> list[dict]:
    """Buy the side a model gives MODEL_EDGE more than its price, at the live price, and hold it to the end."""
    new = []
    for market, chance in priced:
        if market.get("bid") is None or market.get("ask") is None or market["ask"] - market["bid"] > wallet.MAX_SPREAD:
            continue
        if not _can_open(market, held, now) or (market.get("liquidity") or 0) < wallet.MIN_LIQUIDITY:
            continue
        bid, ask = market["bid"], market["ask"]
        side = "yes" if chance - ask >= MODEL_EDGE else "no" if (1 - chance) - (1 - bid) >= MODEL_EDGE else None
        price = side and wallet.buy_at(side, bid, ask)
        if not side or not 0.05 <= price <= 0.95:
            continue
        stake = round(wallet.STAKE * coins, 2)
        shares = math.floor(stake / (price + wallet.fee(market, price)) * 100) / 100
        if stake >= 1 and shares >= (market.get("min_shares") or 0):
            trade = _buy(name, market, side, price, shares, at, bid, ask, model=round(chance, 4))
            new.append(trade)
            held[market["id"]] = trade
            coins -= trade["coins"]
    return new


# ---------- arbitrage ----------

UP = r"\b(reach|reaches|above|over|hit|hits|exceed|exceeds|at least|or more|higher than|greater than)\b|\(high\)"
DOWN = r"\b(dip|dips|below|under|fall|falls|drop|drops|less than|lower than)\b|\(low\)"


def direction(question: str) -> str | None:
    """"up" when a higher threshold is harder to reach, "down" when a lower one is, None when unclear.

    A falling word wins over a rising one: "hit (LOW) $560" is a fall to $560, though it says "hit".
    """
    if re.search(DOWN, question, re.I):
        return "down"
    return "up" if re.search(UP, question, re.I) else None


def threshold(question: str) -> float | None:
    found = re.search(r"\$\s?([\d,]+(?:\.\d+)?)\s*(k|m|b)?\b", question, re.I)
    if not found:
        return None
    return float(found.group(1).replace(",", "")) * {"k": 1e3, "m": 1e6, "b": 1e9}.get((found.group(2) or "").lower(), 1)


def ladders(markets: list[dict]) -> list[list[dict]]:
    """Markets of one event that ask the same question at different dollar thresholds, easiest first.

    "Reach $90k" is easier than "reach $100k"; "dip to $60k" is easier than "dip to $50k".
    """
    groups: dict[tuple[str, str], list[tuple[float, dict]]] = {}
    for market in markets:
        question, level, way = market["question"], threshold(market["question"]), direction(market["question"])
        if level is None or not way or re.search(r"\bbetween\b|\d\s*-\s*\$?\d", question):
            continue
        groups.setdefault((way, re.sub(r"\$\s?[\d,.]+\s*[kmb]?\b", "#", question.lower())), []).append((level, market))
    found = []
    for (way, _), rungs in groups.items():
        ordered = [market for _, market in sorted(rungs, key=lambda pair: pair[0] if way == "up" else -pair[0])]
        # A real mispricing is local: the market as a whole must price the easiest rung above the hardest, and most
        # neighbours easier-first, or the wording was misread. Two rungs cannot show that, so a ladder needs three.
        mids = [(market["bid"] + market["ask"]) / 2 for market in ordered]
        agree = sum(a >= b for a, b in zip(mids, mids[1:]))
        if len(ordered) >= 3 and mids[0] > mids[-1] and agree >= (len(ordered) - 1) / 2:
            found.append(ordered)
    return found


def candidate_sets(events: list[dict]) -> list[tuple[str, list[tuple[dict, str]], int]]:
    """(name, legs, payout): sets of (market, side) that pay at least `payout` coins a share whatever happens.

    Only the shown best prices are used here; `price_set` checks the order book before anything is bought.
    """
    sets = []
    for event in events:
        rows = [market for market in event["markets"] if market.get("bid") is not None and market.get("ask") is not None]
        # Every outcome must be listed and quoted: one missing No would leave the set short.
        if event["neg_risk"] and len(rows) == len(event["markets"]) == event["listed"] >= 2:
            if sum(1 - market["bid"] for market in rows) < len(rows) - 1:
                sets.append((f"all-no:{event['slug']}", [(market, "no") for market in rows], len(rows) - 1))
        for rungs in ladders(rows):
            for i, easy in enumerate(rungs):
                for hard in rungs[i + 1:]:
                    if easy["ask"] + 1 - hard["bid"] < 1:
                        sets.append((f"ladder:{easy['id']}|{hard['id']}", [(easy, "yes"), (hard, "no")], 1))
    return sets


def books(tokens: list[str]) -> dict[str, dict]:
    """The live order book of each token, by token id."""
    reply = requests.post(f"{CLOB}/books", json=[{"token_id": token} for token in tokens], timeout=20)
    reply.raise_for_status()
    return {book["asset_id"]: book for book in reply.json()}


def _best(levels: list[dict], pick) -> tuple[float, float] | None:
    if not levels:
        return None
    price = pick(float(level["price"]) for level in levels)
    return price, sum(float(level["size"]) for level in levels if float(level["price"]) == price)


def price_set(legs: list[tuple[dict, str]], payout: int, found: dict[str, dict]) -> tuple[list[dict], float] | None:
    """Each leg's buying price, the shares on offer there and the Yes quotes, and the profit a share-set makes; None if none."""
    priced, cost = [], 0.0
    for market, side in legs:
        tokens = market.get("tokens") or []
        book = found.get(tokens[0 if side == "yes" else 1]) if len(tokens) == 2 else None
        ask, bid = (_best(book.get("asks") or [], min), _best(book.get("bids") or [], max)) if book else (None, None)
        if not ask or not bid:
            return None
        # Quotes kept as a Yes share's, as every trade records them: a No share's ask is 1 minus the Yes bid.
        yes_bid, yes_ask = (bid[0], ask[0]) if side == "yes" else (1 - ask[0], 1 - bid[0])
        priced.append({"market": market, "side": side, "price": ask[0], "depth": ask[1], "bid": yes_bid, "ask": yes_ask})
        cost += ask[0] + wallet.fee(market, ask[0])
    profit = payout - cost
    return (priced, profit) if profit >= ARB_EDGE * cost else None


def arbitrage(name: str, events: list[dict], coins: float, held: dict, at: str, now: datetime, fetch_books=books) -> list[dict]:
    """Buy each set that is sure to pay more than it costs, as many shares as the book holds, within the stake."""
    new = []
    for label, legs, payout in candidate_sets(events):
        if any(not _can_open(market, held, now) for market, _ in legs) or label in {bought.get("set") for bought in held.values()}:
            continue
        try:
            found = fetch_books([market["tokens"][0 if side == "yes" else 1] for market, side in legs])
        except Exception:
            continue
        priced = price_set(legs, payout, found)
        if not priced:
            continue
        legs_priced, _ = priced
        per_set = sum(leg["price"] + wallet.fee(leg["market"], leg["price"]) for leg in legs_priced)
        shares = math.floor(min([leg["depth"] for leg in legs_priced] + [wallet.STAKE * coins / per_set]) * 100) / 100
        if shares < max(leg["market"].get("min_shares") or 0 for leg in legs_priced) or shares * per_set < 1:
            continue
        for leg in legs_priced:
            trade = _buy(name, leg["market"], leg["side"], leg["price"], shares, at, leg["bid"], leg["ask"],
                         depth=leg["depth"], set=label, pays=payout)
            new.append(trade)
            held[leg["market"]["id"]] = trade
            coins -= trade["coins"]
    return new


# ---------- market making ----------


def _trades_through(market: dict, since: datetime) -> list[float]:
    """Prices, as a Yes share's, of the market's public trades since a moment."""
    rows = []
    for key in ("market", "condition_id"):
        try:
            reply = _get(f"{TRADES}?{key}={market['condition']}&limit=200")
        except Exception:
            continue
        listed = reply if isinstance(reply, list) else (reply or {}).get("data") or []
        rows = [row for row in listed if row.get("condition_id") == market["condition"]]  # the feed may ignore the filter
        if rows:
            break
    tokens = market.get("tokens") or []
    prices = []
    for row in rows:
        if float(row.get("timestamp", 0)) <= since.timestamp():
            continue
        price = float(row["price"])
        prices.append(price if not tokens or row.get("token_id") == tokens[0] else round(1 - price, 6))
    return prices


def _filled(order: dict, market: dict, since: datetime, traded: list[float]) -> float | None:
    """The price the market traded through an order at, strictly better than the order's own, or None if it did not.

    Evidence is a public trade after the order was placed, or a quote now on the other side of it: an
    offer to sell Yes below a Yes buyer's price would have been matched with it. The last trade price is
    not used, as it may predate the order.
    """
    if order["side"] == "yes":  # a Yes buyer is filled when Yes was sold below its price
        seen = traded + ([market["ask"]] if market.get("ask") is not None else [])
        return min((price for price in seen if price < order["price"]), default=None)
    seen = traded + ([market["bid"]] if market.get("bid") is not None else [])  # a No buyer: Yes was bought above 1 - its price
    # Compared in No terms, rounded: 1 - 0.897 is a hair under 0.103, which once let a trade at the order's own price count.
    return min((no for no in (round(1 - price, 6) for price in seen) if no < order["price"]), default=None)


def quotes_for(market: dict) -> tuple[float, float] | None:
    """The market maker's two prices: Yes one tick above the best bid, No one tick above the best No bid."""
    tick, bid, ask = market.get("tick") or 0.01, market.get("bid"), market.get("ask")
    if bid is None or ask is None or ask - bid < MAKER_TICKS * tick - 1e-9:
        return None
    return round(bid + tick, 6), round(1 - ask + tick, 6)


def make_markets(
    name: str, events: list[dict], orders: dict, coins: float, held: dict, at: str, now: datetime, trades_through=_trades_through,
) -> tuple[list[dict], dict]:
    """Check this wallet's resting orders for fills, then quote again. Returns the fills and the orders now resting."""
    by_id = {market["id"]: market for event in events for market in event["markets"]}
    mine = {key: order for key, order in orders.items() if order["wallet"] == name}
    resting = {key: order for key, order in orders.items() if order["wallet"] != name}
    new = []
    for key, order in mine.items():
        market = by_id.get(order["id"])
        if not market:
            continue  # closed or no longer listed: the order lapses
        position = order["id"] + ("#no" if order["side"] == "no" else "")
        through = _filled(order, market, datetime.fromisoformat(order["placed"]), trades_through(market, datetime.fromisoformat(order["placed"])))
        if through is None:
            resting[key] = order
            continue
        partner = held.get(order["id"] if order["side"] == "no" else order["id"] + "#no")
        other = orders.get(f"{name}|{order['id']}|{'no' if order['side'] == 'yes' else 'yes'}")
        # Sized so the other side still fits the stake after this one is paid for: it may cost the dearer price,
        # out of spare coins this fill leaves at no less than 1 - STAKE of today's.
        dearer = max(order["price"], other["price"] if other else 0.0)
        shares = partner["shares"] if partner else math.floor(wallet.STAKE * (1 - wallet.STAKE) * coins / dearer * 100) / 100
        rebate = round(market.get("rebate", 0.0) * shares * wallet.fee(market, order["price"]), 4)
        if shares * order["price"] - rebate > wallet.STAKE * coins + 0.01 or shares < (market.get("min_shares") or 0):
            continue  # the wallet can no longer afford it within the stake: the order lapses
        trade = {
            **_buy(name, market, order["side"], order["price"], shares, at, market["bid"], market["ask"], maker=True,
                   through=through, rebate_rate=market.get("rebate", 0.0), set=order["id"], placed=order["placed"]),
            "id": position, "fee": -rebate, "coins": round(shares * order["price"] - rebate, 2),
        }
        new.append(trade)
        held[position] = trade
        coins -= trade["coins"]
    # Quote again: markets with no fill yet get fresh prices; a market with one side filled keeps the other order where it was.
    quoting = {order["id"] for order in resting.values() if order["wallet"] == name}
    for key in [key for key, order in resting.items() if order["wallet"] == name and order["id"] not in held and order["id"] + "#no" not in held]:
        resting.pop(key)
        quoting.discard(orders[key]["id"])
    eligible = sorted(
        (market for market in by_id.values() if quotes_for(market) and 0.10 <= (market["bid"] + market["ask"]) / 2 <= 0.90
         and (market.get("liquidity") or 0) >= wallet.MIN_LIQUIDITY and 1 <= (_days(market, now) or 0) <= wallet.MAX_DAYS),
        key=lambda market: -market.get("volume", 0),
    )
    for market in eligible:
        if len(quoting) >= MAKER_MARKETS or _open_bets(held) >= wallet.MAX_OPEN:
            break
        if market["id"] in quoting or market["id"] in held or market["id"] + "#no" in held:
            continue
        yes, no = quotes_for(market)
        for side, price in (("yes", yes), ("no", no)):
            resting[f"{name}|{market['id']}|{side}"] = {"wallet": name, "id": market["id"], "side": side, "price": price, "placed": at}
        quoting.add(market["id"])
    return new, resting


# ---------- price model ----------


def parse_price(question: str) -> tuple[str, str, float] | None:
    """(Coinbase product, kind of question, threshold) for a crypto price question, or None.

    Kinds: "above"/"below" at the close, or "up"/"down" for touching the threshold before it.
    """
    text = question.lower()
    product = next((product for word, product in COINS.items() if re.search(rf"\b{word}\b", text)), None)
    level = threshold(question)
    if not product or level is None or re.search(r"\bbetween\b|up or down", text):
        return None
    touch = re.search(r"\b(reach|reaches|hit|hits|dip|dips)\b", text)
    if not touch and re.search(r"\b(above|higher than|greater than)\b", text):
        return product, "above", level
    if not touch and re.search(r"\b(below|lower than|less than)\b", text):
        return product, "below", level
    if touch:
        return product, direction(question), level
    return None


def chance(kind: str, spot: float, level: float, sigma: float) -> float:
    """The chance of each kind of question with no drift, where `sigma` is the volatility over the time left."""
    if sigma <= 0:
        return float({"above": spot > level, "below": spot < level, "up": spot >= level, "down": spot <= level}[kind])
    if kind in ("above", "below"):
        above = NORMAL.cdf((math.log(spot / level) - sigma * sigma / 2) / sigma)
        return above if kind == "above" else 1 - above
    gap = math.log(level / spot) if kind == "up" else math.log(spot / level)
    return 1.0 if gap <= 0 else min(1.0, 2 * (1 - NORMAL.cdf(gap / sigma)))  # reflection: twice the chance of ending past it


def coin(product: str) -> tuple[float, float]:
    """(price now, volatility per hour) from Coinbase's last 300 hourly candles."""
    candles = _get(f"https://api.exchange.coinbase.com/products/{product}/candles?granularity=3600")
    closes = [row[4] for row in sorted(candles)]
    moves = [math.log(b / a) for a, b in zip(closes, closes[1:])]
    spot = float(_get(f"https://api.exchange.coinbase.com/products/{product}/ticker")["price"])
    return spot, statistics.stdev(moves)


def price_chances(events: list[dict], now: datetime, read=coin) -> list[tuple[dict, float]]:
    # ponytail: Coinbase stands in for the exchange each market names (often Binance); they differ by a few dollars
    priced, known = [], {}
    for market in (market for event in events for market in event["markets"]):
        parsed, days = parse_price(market["question"]), _days(market, now)
        if not parsed or not days or days <= 0:
            continue
        product, kind, level = parsed
        try:
            known[product] = known.get(product) or read(product)
        except Exception:
            continue
        spot, hourly = known[product]
        priced.append((market, min(0.99, max(0.01, chance(kind, spot, level, hourly * math.sqrt(days * 24))))))
    return priced


# ---------- weather model ----------


def bucket(title: str) -> tuple[float, float] | None:
    """The temperatures a market's band covers, in whole degrees as reported: "15°C", "54-55°F", "7°C or below"."""
    text = title.replace("−", "-").replace("–", "-")
    span = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:-|to)\s*(-?\d+(?:\.\d+)?)", text)
    if span:
        return float(span.group(1)), float(span.group(2))
    single = re.search(r"-?\d+(?:\.\d+)?", text)
    if not single:
        return None
    if re.search(r"or (below|less|lower)", text, re.I):
        return -math.inf, float(single.group())
    if re.search(r"or (above|higher|more)", text, re.I):
        return float(single.group()), math.inf
    return float(single.group()), float(single.group())


def station(event: dict) -> tuple[float, float] | None:
    code = re.search(r"\(([A-Z]{4})\)", event["description"])
    if code:
        return STATIONS.get(code.group(1))
    if "hong kong observatory" in event["description"].lower():
        return STATIONS["HKO"]
    return None


def weather_chances(events: list[dict], now: datetime, read=None) -> list[tuple[dict, float]]:
    """Each band's chance: the share of ensemble members whose day's high falls in it, each blurred by the forecast's usual error."""
    read = read or (lambda url: _get(url))
    priced = []
    for event in events:
        where, day = station(event), re.search(r"on (\w+ \d+)\?", event["title"])
        unit = "fahrenheit" if "°F" in " ".join(market["group"] for market in event["markets"]) else "celsius"
        bands = [(market, bucket(market["group"])) for market in event["markets"]]
        if not where or not day or not event["markets"] or any(band is None for _, band in bands):
            continue
        closes = _days(event["markets"][0], now)
        if closes is None or closes < 0.5:
            continue  # the day is mostly over: what has been observed matters more than any forecast
        try:
            date = datetime.strptime(f"{day.group(1)} {event['end'][:4]}", "%B %d %Y").date()
            reply = read(
                f"https://ensemble-api.open-meteo.com/v1/ensemble?latitude={where[0]}&longitude={where[1]}&daily=temperature_2m_max"
                f"&models=gfs_seamless,ecmwf_ifs025&temperature_unit={unit}&timezone=auto&start_date={date}&end_date={date}"
            )
            members = [values[0] for key, values in reply["daily"].items() if key.startswith("temperature_2m_max") and values and values[0] is not None]
        except Exception:
            continue
        if len(members) < 10:
            continue
        blur = 1.8 if unit == "fahrenheit" else 1.0  # the usual error of a model's daily high at one station
        # ponytail: no correction for each station's own bias; learn it from resolved markets if this wallet ever earns
        for market, (low, high) in bands:
            share = statistics.mean(NORMAL.cdf((high + 0.5 - m) / blur) - NORMAL.cdf((low - 0.5 - m) / blur) for m in members)
            priced.append((market, min(0.99, max(0.01, share))))
    return priced


# ---------- one pass ----------


def run(trades: list[dict], outcomes: dict, orders: dict, at: str, slow: bool) -> tuple[list[dict], dict, list[str]]:
    """One pass of every lab wallet (and the Trader, if it follows one). Returns the new trades, the resting orders and notes.

    `slow` also runs the models, whose inputs change by the hour rather than the minute.
    """
    now = datetime.fromisoformat(at)
    notes, new = [], []
    events = snapshot(now)
    weather = []
    if slow:
        try:
            weather = weather_events(now)
        except Exception as error:
            notes.append(f"weather markets unreadable: {type(error).__name__}")
    chances: dict[str, list] = {}
    if slow:
        chances[PRICE] = price_chances(events, now)
        chances[WEATHER] = weather_chances(weather, now)
    followed = {name for name in wallet.plan(trades, outcomes).values() if name in wallet.LAB}
    acting = [(name, name) for name in wallet.LAB] + [(wallet.TRADER, name) for name in sorted(followed)]
    for name, strategy in acting:
        coins, held, _ = wallet.book(name, trades + new, outcomes)
        if strategy == ARB:
            made = arbitrage(name, events, coins, held, at, now)
        elif strategy == MAKER:
            made, orders = make_markets(name, events, orders, coins, held, at, now)
        elif strategy in chances:
            made = model_bets(name, chances[strategy], coins, held, at, now)
        else:
            made = []
        new += made
        if made:
            notes.append(f"{name} ({strategy}): {len(made)} bought")
    notes.append(f"{len(events)} events read, {len(candidate_sets(events))} possible sets, {len(orders)} orders resting"
                 + (f", {len(chances.get(PRICE, []))} price and {len(chances.get(WEATHER, []))} weather markets priced" if slow else ""))
    return new, orders, notes
