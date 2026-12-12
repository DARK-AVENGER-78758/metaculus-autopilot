# Project context

A written snapshot of what this project is and how it got here. It is refreshed when the
dashboard code is redeployed, not live from the chat. For live numbers, see the other tabs.

## What this is

An automated forecasting bot. It reads open prediction questions, forecasts them with free
language models, and (for Polymarket) practices betting on the forecasts with fake coins to
test whether any way of betting would make money. No real money is involved anywhere, and the
bot has no account or wallet on any betting site.

## Who does what

- The forecasts are made by **NVIDIA's free hosted models**, not by Claude. Claude wrote the
  code; those models run inside it. The running bot never calls Claude.
- Everything runs on **GitHub Actions**. Each run starts the next one itself, so the bot keeps
  going on its own. GitHub's schedule and a second workflow are backups that restart it if it
  stalls.
- Claude's role is oversight only: watching, reporting, and fixing a bug if one appears. That
  oversight runs only while a Claude Code session is open; the bot runs with or without it.

## How the practice betting works

Ten betting rules each start with 1,000 fake coins and trade by themselves on the markets the
bot forecasts. They buy at the live asking price, sell at the live bid, and pay each market's
real Polymarket fee. A referee replays every trade on each run to confirm none broke the
rules (fixed 2% stake, live prices, no trade after the result was known). A "self-trained"
wallet learns, per kind of market, which rule has made coins and follows it. The goal set by
the owner is to turn 1,000 fake coins into 5,000 by winning bets only.

Since 1 Dec 2026 an eleventh wallet, the **Trader**, is the one meant to stand on its own with
nobody (Claude included) involved. It bets only with a rule whose record is proven (40+ closed
bets, a gain per bet 3+ standard errors above zero, ahead in both halves of its record), and
only on markets still open. With no proven rule it keeps its coins: its worst case is staying
at 1,000. The other ten wallets are its research lab. No setting can force a profit; the
Trader can only bet on one once the evidence shows it.

Since 2 Dec 2026 a **fast lane** runs four more wallets every three minutes, none of which uses
the bot's forecast (lab.py):

- **Arbitrage** buys a set of shares only when it is sure to pay more than it costs after
  fees, whatever happens: the No side of every outcome of a multi-outcome market, or two rungs
  of a price ladder priced the wrong way round. It buys only the shares the order book holds.
- **Market maker** posts buy orders inside the spread on both sides instead of paying the
  asking price. An order counts as filled only when Polymarket's public trades or order book
  show the market trading through its price. It pays no fee and earns the maker rebate;
  liquidity rewards are not counted.
- **Price model** prices crypto threshold markets from the coin's recent volatility (Coinbase).
- **Weather model** prices daily highest-temperature markets from about 80 weather-model runs
  (Open-Meteo) at the station each market settles on.

The main lane now waits ten minutes between runs (was thirty), and markets closing within
hours have their news checked on every run.

## What the evidence says so far

- After 10 live days (630 closed bets): the bot right 74% against the market price's 80%;
  all wallets together −1,572 of 10,000 coins; backing the bot loses clearly (t −4.1);
  only the favourite-buying rules are slightly up (+3%, t +1.4 and +0.8: not yet proof).
- Betting on the bot's forecasts lost money across 746 past questions and the first live week.
- "In profit" on the Wallets tab means a statistically clear gain: 40+ closed bets and a
  margin of 2.5+. A few coins up on a few bets is luck.
- No profit has been shown. With ten wallets running, one being ahead early is more likely
  luck than skill, so a lead is only believed once it holds past 40 bets.

## Things that were declined

- Connecting the bot to place real bets on Polymarket (banned where the owner lives; the
  evidence also says it would lose money). The bot only reads public prices.
- A website to covertly track a person's location. That is stalkerware and was refused.

## Honest limits

- This context tab is a snapshot, not a live feed of the chat.
- Free-tier risks that could quietly stall the bot over weeks: GitHub disabling idle scheduled
  workflows after 60 days, the free NVIDIA key being throttled or expiring, and the cached
  state being evicted after about 7 days unused (costs accuracy, not uptime).
