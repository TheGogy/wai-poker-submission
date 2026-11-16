# fastpoker

`poker/internals/engine.py`'s `Match` in Rust, with Python bindings, for RL. It plays the same as the Python engine, chip
for chip (`experiments/tests/test_fastpoker.py` checks it over thousands of hands under varied rules), and is about 100x
faster driven a call at a time from Python, or ~5M decisions/s through `VecEnv`.

Left out: the visualiser's frames, the time limit, and the tournament's multiple tables (one `Match` is one table).

```bash
uv pip install -e experiments/fastpoker      # builds with maturin; run again after changing the Rust
cd experiments/fastpoker && cargo test       # the Rust tests, without Python
python experiments/tests/test_fastpoker.py   # same chips as poker, and timings
python experiments/tests/test_rust_bots.py   # the Rust bots play as the Python ones
python experiments/fastpoker/gen_tables.py   # after refitting archetypes.py, pushfold_equity.py, ...
```

Cards are `rank * 4 + suit` (ranks from two, suits in `poker.card.Suit` order). Seats are numbered as in Python's `Match`.

## Training: `VecEnv`

Many tables stepped together. Each one plays hand after hand, and a finished match is replaced straight away, so every
table always has a player to act.

```python
import fastpoker, torch

env = fastpoker.VecEnv(1024, players=6, seed=0)       # rules=fastpoker.rules("my_rules.yaml"), fractions=[...]
obs = env.reset()                                      # dict of numpy arrays, one row per table
while True:
    logits = policy(torch.from_numpy(obs["cards"]), torch.from_numpy(obs["feats"]))
    logits[~torch.from_numpy(obs["mask"])] = -torch.inf
    actions = torch.distributions.Categorical(logits=logits).sample().numpy()
    obs, rewards, hand_done, match_done = env.step(actions)
```

- `obs["cards"]` `[N, 6, 4, 13]`: hole cards, flop, turn, river, whole board, hole cards with board (as AlphaHoldem).
- `obs["feats"]` `[N, FEATS_LEN]`: for each of the first 8 players dealt in, from the player to act round the table,
  folded, all in, stack, bet this round, button, small and big blind, and chips put in on each street; then the pot, to
  call, min raise, ante, the street, players dealt in and left, and the most chips we've begun a hand with (as a bot
  sees it, at its first turn of each hand); then `OPP_FEATS` for each of the same players, what a tracker (the
  bots' `tracker.rs`, as `common/tracker.py`) has seen them do all match: hands seen, vpip, pfr, 3-bets and folds to
  them, each kind of action by context, average raise sizes, and this hand's raises and calls. Each seat played from
  Python has its own tracker, which sees each of its turns once. Chips are in big blinds. Features are only ever added at the end, so a
  network trained on fewer reads the first of them. Every feature can be worked
  out from the `GameState`s a bot is given (`experiments/common/policy_net.py` does, and the tests check it), so a
  policy trained on them can play in the competition. See `src/obs.rs`.
- `obs["extra"]` `[N, HAND_FEATS + 8 * SHOWN_FEATS]`, only with `VecEnv(..., extra=True)` (for `alphaholdem.py --reads`):
  what a player works out before deciding, so a network needn't learn to. First our hand and the spot, each from 0 to 1:
  equity against one random hand and against one for each player left in (a table before the flop, 200 samples after,
  the same for the same cards), the starting hand's rank, the hand made so far, draws, the board's texture, pot odds,
  the stack behind as a share of it and the pot, the share of our stack a call costs, the players who act after us on
  later streets, and how far through the blind level we are. Then for each of the same players as `feats`, what they
  have shown down all match: showdowns and the share they came out ahead at, and a count and the mean hand strength of
  what they held when they went all in, raised or only called before the flop, and bet (with the share of those which
  were weak) or only called after it. All of it follows from `GameState` (`previous_hands` has what was shown), but only
  `src/obs.rs` works it out, so nothing trained on it plays in the competition as it is. `fastpoker.Reader().extra(state)`
  gives a bot of the Python engine the same numbers (once for each of its turns), and `fastpoker.Net(path).logits(cards, feats)`
  runs a network `alphaholdem.py --export` wrote (`src/net.rs`), so `distilled/alphaholdem_reads.py` plays a `--reads` network
  without torch or numpy.
- `obs["mask"]` `[N, A]`: fold, check/call, a raise by each of `fractions` of the pot after calling (default
  `FRACTIONS = [0.5, 0.75, 1, 2]`), all in. Raises the engine would turn into all in are masked.
- `obs["seat"]` `[N]`: which seat is acting, so one policy can play every seat in self-play.
- `rewards` `[N, players]`: big blinds each seat won or lost in the hand, on the step whose action finished it. Zero-sum.
  Credit them to each seat's decisions in that hand yourself, as `experiments/deep/alphaholdem.py` does.
- With `VecEnv(..., reward="score")`, `rewards` is instead what each hand finished in the step added to each seat's
  competition score, in starting stacks: its peak chips going up, and `BONUS_CHIPS` for every player it outlasts
  (`tournament.py`'s places, players going out on the same hand placed by the chips they began it with). Over a match
  they add up to each seat's score, less the starting stack and one bonus. `env.busted` `[N, players]` says who went out
  in the step, which ends that seat's run of decisions.

## Our bots, in Rust: `src/bots/`

`fastpoker.BOTS` are our Python bots ported line for line: every bot in `examples/`, the pool's `folder`, `caller`,
`maniac`, `pusher`, `wild` (random actions), `shifter` (switches archetype every 20-120 decisions) and `trapper`
(slow-plays), and `shallow/`'s `lean`, `bayes_reader`, `ranger`, `ranger_reads`, `rulebook`, `rulebook_reads`, `hybrid`,
`bully`, `simple` and `gto` (a balanced, read-free bot that plays each hand as
part of its own range (minimum defence frequency, value-to-bluff ratios by bet size), to train against something that
doesn't reward exploiting). The ones that take equity against random hands (`rulebook`, `bully`, `simple`) take at most 1000
samples of it. `experiments/tests/test_rust_bots.py` checks each one gives the
same action as its Python original at every decision of hundreds of matches (with their random numbers and Monte Carlo
equity swapped for stand-ins both sides compute the same way, so even the randomised bots must agree exactly).

```python
env = fastpoker.VecEnv(8192, 8, bots=["bayes_reader", "lean", "call"], bot_share=0.5)
env.owners     # [tables, players]: each seat's bot, by its index in bots, or -1 for a seat decided from Python
```

`VecEnv` plays the bots' seats itself, on every core, so `step` only ever returns decisions for the other seats. Each
seat of a new match is a bot with chance `bot_share` (any of `bots` equally; repeat a name to weight it), and every
table keeps at least one seat for Python. A match ends once only bots have chips. `Match.add_bot(seat, name)` and
`Match.bot_action()` play one at a single table.

The tables they share with the Python bots (the archetypes, push/fold equities, preflop ranks and rulebook tiers) are
written into `src/bots/tables.rs` from the Python modules by `gen_tables.py`: run it again after refitting any of them.
The test fails if they're out of date.

## Playing against our Python bots: `Match`

One table, a decision at a time. `fastpoker.game_state(match, seat)` builds the `GameState` a Python bot would get, and
`fastpoker.act(match, action)` plays its `Action`, so the bots in `experiments/` can sit at the same table as a policy
using `match.observe()` and `match.act_discrete(a)`.

```python
m = fastpoker.Match(6, seed=0)
while not m.done:
    m.start_hand()                   # or start_hand(deck) to deal a given deck from the end
    while m.to_act is not None:
        seat = m.to_act
        fastpoker.act(m, bots[seat](fastpoker.game_state(m, seat, ids)))
    print(m.hand_rewards, m.stacks)
```
