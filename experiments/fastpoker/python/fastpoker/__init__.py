"""poker's Match in Rust, for playing many hands fast. See README.md."""

from ._core import (BOTS, CARD_PLANES, FEATS_LEN, FRACTIONS, HAND_FEATS, MAX_SEATS, OPP_FEATS, SHOWN_FEATS, Match, Net, Reads, Rules, VecEnv, evaluate, monte_carlo, monte_carlo_equity,
                    ranked_equity, unpack)

from poker.action import Action
from poker.card import Card, Rank, Suit
from poker.game_state import GameState, HandAction, HandRecord
from poker.player import Blind, MyPlayer, Player

__all__ = ["BOTS", "CARD_PLANES", "FEATS_LEN", "FRACTIONS", "HAND_FEATS", "MAX_SEATS", "OPP_FEATS", "SHOWN_FEATS", "Match", "Net", "Reads", "Rules", "VecEnv", "evaluate", "monte_carlo", "monte_carlo_equity",
           "ranked_equity", "unpack", "rules", "card_code", "to_card", "game_state", "act", "Reader"]

RANKS = list(Rank)
KINDS = {kind.value: kind for kind in Action.Kind}
SUITS = list(Suit)
BLINDS = {"small": Blind.SMALL, "big": Blind.BIG, None: None}


def rules(path=None) -> Rules:
    # The rules as poker reads them, from rules.yaml with any changes in the given file
    from poker.internals.rules import Rules as PokerRules

    theirs = PokerRules(path)
    ours = Rules()

    for name in ("hands", "stack", "small_blind", "big_blind", "blinds_up_every_orbits", "blinds_up_every_hands", "cut_every_orbits", "cut_every_hands", "ante_from_orbit", "ante_from_level"):
        setattr(ours, name, getattr(theirs, name))

    ours.blind_levels = [float(level) for level in theirs.blind_levels]
    ours.cut_share = float(theirs.cut_share)
    ours.ante = float(theirs.ante)
    return ours


def card_code(card: Card) -> int:
    return RANKS.index(card.rank) * 4 + SUITS.index(card.suit)


def to_card(code: int) -> Card:
    return Card(RANKS[code >> 2], SUITS[code & 3])


def game_state(match: Match, seat: int, ids: list[int] | None = None) -> GameState:
    # What a Python AI in that seat would be given, so the bots in experiments/ can play on this engine
    (me, hole, players, pot, board, small_blind, big_blind, min_raise, ante), (history, records) = match.state(seat)
    ident = (lambda index: ids[index]) if ids is not None else (lambda index: None)
    my_player = None
    seen = []

    for index, blind, folded, stack, bet in players:
        if index == me:
            my_player = MyPlayer(id=ident(index), blind=BLINDS[blind], chips_in_stack=stack, chips_bet=bet, hole_cards={to_card(code) for code in hole})
            seen.append(my_player)
        else:
            seen.append(Player(id=ident(index), blind=BLINDS[blind], has_folded=folded, chips_in_stack=stack, chips_bet=bet))

    def actions(moves):
        return [HandAction(id=ident(index), street=street, kind=KINDS[kind], chips_bet=bet, all_in=all_in) for index, street, kind, bet, all_in in moves]

    previous_hands = [
        HandRecord(number=number, small_blind=small, big_blind=big, ante=hand_ante,
                   players=[Player(id=ident(index), blind=BLINDS[blind], has_folded=folded, chips_in_stack=stack, chips_bet=bet) for index, blind, folded, stack, bet in hand_players],
                   board=[to_card(code) for code in hand_board], actions=actions(moves), shown={ident(index): {to_card(code) for code in cards} for index, cards in shown},
                   won={ident(index): amount for index, amount in won})
        for number, small, big, hand_ante, hand_players, hand_board, moves, shown, won in records
    ]

    return GameState(my_player=my_player, players=seen, chips_in_pot=pot, community_cards={to_card(code) for code in board}, small_blind=small_blind, big_blind=big_blind, min_raise=min_raise, ante=ante,
                     history=actions(history), previous_hands=previous_hands)


def act(match: Match, action: Action) -> bool:
    # Plays a poker Action for the player to act. Returns whether it was a mistake, which is played as a check or fold.
    return match.act(action.kind.value, action.amount or 0)


class Reader:
    # alphaholdem.py --reads' "extra" (see src/obs.rs) for one bot of the Python engine, from the GameStates it is given.
    # Call extra once for each of its turns, as each finished hand is in the previous_hands of only one of them.
    def __init__(self):
        self.reads = Reads()
        self.ids: dict = {}  # Each player's id as a small number, as Rust keeps what they showed by it
        self.number = 0  # The last hand finished
        # shortcut: the blind level's length is rules.yaml's, and its hands are counted from the hand's number, which is
        # wrong with other rules or once tables merge and their levels are brought into step; a bot isn't told either
        self.every = rules().blinds_up_every_hands

    def extra(self, state: GameState) -> list[float]:
        def index(id) -> int:
            return self.ids.setdefault(id, len(self.ids))

        for record in state.previous_hands:
            self.reads.learn([(index(p.id), p.chips_bet) for p in record.players], [card_code(card) for card in record.board],
                             [(index(a.id), a.street, a.kind.value, a.all_in) for a in record.actions],
                             [(index(id), [card_code(card) for card in cards]) for id, cards in record.shown.items()],
                             [(index(id), amount) for id, amount in record.won.items()])
            self.number = record.number

        players = state.players
        me = next(i for i, p in enumerate(players) if p is state.my_player)
        small = next(i for i, p in enumerate(players) if p.blind is Blind.SMALL)
        at_level = self.number % self.every + 1 if self.every else 0
        return self.reads.extra(me, [card_code(card) for card in state.my_player.hole_cards], [card_code(card) for card in state.community_cards],
                                [(index(p.id), p.has_folded, p.chips_in_stack, p.chips_bet) for p in players], state.chips_in_pot, small, at_level, self.every)
