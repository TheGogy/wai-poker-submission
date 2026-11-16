"""Writes src/bots/tables.rs, the tables the Rust bots share with the Python ones, from the Python modules themselves, so
the two can't drift apart. Run it again after refitting any of them (fit_archetypes.py, fit_pushfold.py, ...):

    python experiments/fastpoker/gen_tables.py

A hand is (high rank * 13 + low rank) * 2 + suited, with ranks from 0 for a two to 12 for an ace.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "common"), str(ROOT / "experiments" / "shallow")]

import archetypes  # noqa: E402
import bayes_reader  # noqa: E402
import ranger_params  # noqa: E402
import rulebook_params  # noqa: E402
from pushfold_equity import EQUITY  # noqa: E402
from ranges import COMBOS, PREFLOP  # noqa: E402

OUT = Path(__file__).resolve().parent / "src" / "bots" / "tables.rs"
RANKS = "23456789TJQKA"
SUITS = "shdc"  # The order of poker.card.Suit, as fastpoker's cards are rank * 4 + suit
LABELS = ["EP", "MP", "CO", "BTN", "SB", "BB"]
CONTEXTS = ["pre", "pre_raised", "post", "post_bet"]
KINDS = ["fold", "check", "call", "raise", "shove"]
KEYS = ["none", "called", "raised", "reraised"]


def hand(text: str) -> int:
    # "AKs", "AKo", "AK" (offsuit) or "AA"
    high, low = sorted((RANKS.index(text[0]), RANKS.index(text[1])), reverse=True)
    return (high * 13 + low) * 2 + (text[2:] == "s")


def card(text: str) -> int:
    return RANKS.index(text[0]) * 4 + SUITS.index(text[1])


def number(x: float) -> str:
    return "f64::NAN" if x != x else repr(float(x))


def array(values) -> str:
    return "[" + ", ".join(number(v) if isinstance(v, (int, float)) else v for v in values) + "]"


def by_hand(table: dict[str, object], default) -> list:
    out = [default] * 338
    for text, value in table.items():
        out[hand(text)] = value
    return out


def main():
    order = list(archetypes.LIKELIHOOD)
    lines = [
        "// Written by gen_tables.py from the Python bots' modules. Don't edit.",
        "#![allow(clippy::all)]",
        "",
        "// ranges.PREFLOP: each hand's equity against one random hand, rescaled to 0.16-0.86",
        f"pub const PREFLOP: [f64; 338] = {array(by_hand({k: v for k, v in _preflop().items()}, 0.0))};",
        "",
        "// ranges.COMBOS: every two cards, strongest first, with ties as Python sorts them",
        f"pub const COMBOS: [(u8, u8); 1326] = [{', '.join(f'({card(a)}, {card(b)})' for _, a, b in COMBOS)}];",
        "",
        "// pushfold_equity.EQUITY: each hand's all-in equity against each twentieth of hands",
        f"pub const EQUITY: [[f64; 20]; 338] = [{', '.join(array(row) for row in by_hand(EQUITY, [0.0] * 20))}];",
        "",
        "// rulebook_params.HAND_TIERS, as each hand's tier (0 for none)",
        f"pub const TIER: [f64; 338] = {array(by_hand({h: s for s, hs in rulebook_params.HAND_TIERS for h in hs}, 0.0))};",
        "",
        "// rulebook_params, by position label: EP, MP, CO, BTN, SB, BB (with the Python defaults for any not given)",
        f"pub const OPEN_THRESHOLD: [f64; 6] = {array([rulebook_params.OPEN_THRESHOLD.get(p, 0.54) for p in LABELS])};",
        f"pub const POSITION_BONUS: [f64; 6] = {array([rulebook_params.POSITION_BONUS.get(p, 0.0) for p in LABELS])};",
        f"pub const OPEN_SIZE: [f64; 6] = {array([rulebook_params.OPEN_SIZE.get(p, rulebook_params.OPEN_SIZE['other']) for p in LABELS])};",
        "",
        "// archetypes.py, in its order: LIKELIHOOD[archetype][context][kind], NaN where it has none, and RANGES[archetype][key]",
        f"pub const ARCHETYPES: [&str; {len(order)}] = [{', '.join(repr(a).replace(chr(39), chr(34)) for a in order)}];",
        f"pub const MANIAC: usize = {order.index('maniac')};",
        f"pub const LIKELIHOOD: [[[f64; 5]; 4]; {len(order)}] = [{', '.join(array(array(archetypes.LIKELIHOOD[a].get(f'{c}:{k}', float('nan')) for k in KINDS) for c in CONTEXTS) for a in order)}];",
        f"pub const RANGES: [[[f64; 20]; 4]; {len(order)}] = [{', '.join(array(array(archetypes.RANGES[a][key]) for key in KEYS) for a in order)}];",
        "",
        "// bayes_reader.py",
        f"pub const PRIOR: [f64; {len(order)}] = {array([bayes_reader.PRIOR[a] for a in order])};",
        f"pub const TEMPER: f64 = {number(bayes_reader.TEMPER)};",
        f"pub const PRIOR_WEIGHT: f64 = {number(bayes_reader.PRIOR_WEIGHT)};",
        "",
        "// ranger_params.py",
        *(f"pub const {name}: {'usize' if name == 'MC_SIMS' else 'f64'} = {getattr(ranger_params, name) if name == 'MC_SIMS' else number(getattr(ranger_params, name))};"
          for name in ("MC_SIMS", "OPEN_BASE", "THREEBET_VALUE", "COMMIT_FLOOR", "COMMIT_STACKOFF", "SURVIVAL_TAX", "BARREL_FOLD_GATE")),
        "",
    ]
    text = "\n".join(lines)

    if "--check" in sys.argv:
        if OUT.read_text() != text:
            raise SystemExit(f"{OUT} is out of date: run python experiments/fastpoker/gen_tables.py")
        return

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(f"Wrote {OUT}")


def _preflop() -> dict[str, float]:
    # PREFLOP is keyed by (high, low, suited) values from 2 to 14
    return {RANKS[a - 2] + RANKS[b - 2] + ("s" if s else "o" if a != b else ""): v for (a, b, s), v in PREFLOP.items()}


if __name__ == "__main__":
    main()
