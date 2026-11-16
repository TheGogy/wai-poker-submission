// experiments/shallow/gto.py: a balanced, game-theory style bot to train against. It takes no reads, assumes everyone
// plays as it does, and plays each hand as part of its own range, so a policy that wins by exploiting the other bots
// gets nothing extra from it.
//
// Not a solved strategy (8-max no-limit can't be solved), but the shape of one:
// - Preflop: open the top share of hands for the seat, push or fold when short, and against a raise continue with the
//   hands whose equity against the raiser's range (what this bot would raise there) beats the price, re-raising the
//   best of them and some suited hands just short of a call.
// - After the flop: keep its own range (every combo it would have played the same way), rank it on the board, bet the
//   top of it with bluffs from the bottom (draws first) in the toy-game ratio for the size, and against a bet defend
//   the minimum defence frequency, raising the top of that and some draws.

use super::hands::{has_flush_draw, has_straight_draw};
use super::ranges::{hand_key, INFO};
use super::spot::{Decision, Spot};
use super::tables::{COMBOS, EQUITY};
use super::tracker::Tracker;
use super::{Blind, Bot, Chance, View};
use crate::eval::evaluate;
use crate::game::Kind;

// The share of hands to open with by how many players are left to act behind, and heads-up
const OPEN: [f64; 8] = [0.15, 0.50, 0.45, 0.30, 0.24, 0.20, 0.17, 0.15]; // The big blind's is its raise over limps
const OPEN_HEADS_UP: f64 = 0.80;
const NARROW: f64 = 0.30; // A raise is made with the top this share of the hands that would call
const SHORT_BB: f64 = 12.0; // Push or fold at this many big blinds or fewer
const VALUE: [f64; 4] = [0.0, 0.40, 0.35, 0.30]; // The share of our range bet for value heads-up, by street
const BLUFF_BOOST: [f64; 4] = [0.0, 2.0, 1.5, 1.0]; // Bluffs over the river's ratio, as draws still have equity

#[derive(Default)]
pub struct Gto {
    tracker: Tracker,
    hand: u32,
    range: Vec<f64>, // Our weight on each of COMBOS, this hand
}

// Players left to act after a seat preflop, which ends with the big blind
fn behind(v: &View, seat: usize) -> usize {
    let n = v.players.len();
    let big = v.players.iter().position(|p| p.blind == Some(Blind::Big)).unwrap_or(n - 1);
    (big + n - seat) % n
}

fn open_share(v: &View, seat: usize) -> f64 {
    if v.players.len() == 2 { OPEN_HEADS_UP } else { OPEN[behind(v, seat).min(7)] }
}

// The share shoved when short: the open share at ten big blinds, wider below
fn push_share(open: f64, bbs: f64) -> f64 {
    (open * (10.0 / bbs.max(1.0)).powf(0.7)).min(1.0)
}

// Our equity against the strongest share of hands
fn equity_vs_top(key: usize, share: f64) -> f64 {
    let total = share.clamp(0.05, 1.0) * 20.0; // In twentieths, as EQUITY's columns
    let (mut left, mut eq) = (total, 0.0);

    for &e in &EQUITY[key] {
        let take = left.min(1.0);
        eq += take * e;
        left -= take;

        if left <= 0.0 {
            break;
        }
    }

    eq / total
}

impl Gto {
    // What any hand with this key does here, so the same rule both plays ours and narrows our range. above is our range's
    // share of hands stronger than it, or 1 if we've yet to play this hand.
    fn preflop(&self, s: &Spot, v: &View, key: usize, above: f64) -> Decision {
        use Decision::*;
        let bb = s.big_blind as f64;
        let top = |share: f64| INFO.key_stronger[key] < share;
        let bbs = s.effective_stack as f64 / bb;

        if s.current_bet <= s.big_blind {
            let open = if s.can_check { OPEN[0] } else { open_share(v, s.seat) };

            if bbs <= SHORT_BB {
                return if top(push_share(open, bbs)) { AllIn } else { Check };
            }

            let size = 2.5 + self.tracker.limpers as f64 + 0.5 * (v.my().blind == Some(Blind::Small)) as u8 as f64;
            return if top(open) { s.raise_to(bb * size) } else { Check };
        }

        // The raiser's range: an all in from a short stack is a push, and each raise after the first narrows it
        let raiser = &v.players[s.raiser_seat.unwrap_or(s.seat)];
        let range = if raiser.stack == 0 {
            push_share(open_share(v, s.raiser_seat.unwrap_or(s.seat)), raiser.bet as f64 / bb)
        } else {
            open_share(v, s.raiser_seat.unwrap_or(s.seat)) * NARROW.powf((self.tracker.preflop_raises.max(1) - 1) as f64)
        };
        let eq = equity_vs_top(key, range);
        let value = top(range * NARROW);
        // Re-raised, defend the minimum defence frequency of our range, so raising every time doesn't win it
        let defend = above < 1.0 - (s.owed as f64 / s.pot as f64).min(1.0);

        if raiser.stack == 0 {
            return if eq >= s.pot_odds || defend { Call } else { Fold };
        }

        // Short, or a call would take a third of our stack: all in or nothing, needing the equity to get it all in
        if bbs <= SHORT_BB || s.owed * 3 >= s.stack {
            return if value || defend || eq >= s.stack as f64 / (s.pot + 2 * s.stack - s.owed) as f64 { AllIn } else { Fold };
        }

        let realise = if v.my().blind.is_some() { 0.8 } else { 0.95 }; // Out of position after the flop, it realises less
        let raise = s.raise_to(s.current_bet as f64 * if self.tracker.preflop_raises >= 2 { 2.3 } else if realise < 0.9 { 4.0 } else { 3.0 });

        if value {
            return raise;
        }

        if eq * realise >= s.pot_odds || defend {
            return Call;
        }

        if key % 2 == 1 && eq * realise >= s.pot_odds - 0.06 {
            return raise; // Bluff with suited hands just short of a call, which block little but play well when called
        }

        Fold
    }

    // For each hand, the share of our range stronger than it preflop, or all 1s while our range is every hand
    fn above(&self) -> [f64; 338] {
        let mut above = [1.0f64; 338];
        let total: f64 = self.range.iter().sum();

        if total < COMBOS.len() as f64 {
            let key = |i: usize| hand_key(&[COMBOS[i].0, COMBOS[i].1]);
            let mut order: Vec<usize> = (0..COMBOS.len()).filter(|&i| self.range[i] > 0.0).collect();
            order.sort_by(|&a, &b| INFO.key_stronger[key(a)].total_cmp(&INFO.key_stronger[key(b)]));
            let mut stronger = 0.0;

            for i in order {
                above[key(i)] = above[key(i)].min(stronger / total);
                stronger += self.range[i];
            }
        }

        above
    }

    // Every combo still in our range, by where it ranks in it on this board: (index, its share of our range below it, its
    // share of our range before it as a bluff, draws first and then the weakest)
    fn ranked(&mut self, s: &Spot) -> Vec<(usize, f64, f64, bool)> {
        let board_mask = s.board.iter().fold(0u64, |m, &c| m | 1 << c);
        let mut cards = [0u8; 7];
        cards[2..2 + s.board.len()].copy_from_slice(&s.board);
        let mut combos = Vec::with_capacity(COMBOS.len());

        for (i, &(a, b)) in COMBOS.iter().enumerate() {
            if (1u64 << a | 1u64 << b) & board_mask != 0 {
                self.range[i] = 0.0;
            }

            if self.range[i] == 0.0 {
                continue;
            }

            (cards[0], cards[1]) = (a, b);
            let draw = s.street < 3 && (has_flush_draw(&[a, b], &s.board) || has_straight_draw(&[a, b], &s.board).0);
            combos.push((i, evaluate(&cards[..2 + s.board.len()]), draw));
        }

        let total: f64 = combos.iter().map(|&(i, ..)| self.range[i]).sum();
        combos.sort_by_key(|&(_, strength, _)| strength);
        let mut q = vec![0.0; COMBOS.len()];
        let (mut below, mut start) = (0.0, 0);

        while start < combos.len() {
            let end = start + combos[start..].iter().take_while(|c| c.1 == combos[start].1).count();
            let tied: f64 = combos[start..end].iter().map(|&(i, ..)| self.range[i]).sum();

            for &(i, ..) in &combos[start..end] {
                q[i] = (below + tied / 2.0) / total;
            }

            (below, start) = (below + tied, end);
        }

        combos.sort_by_key(|&(_, _, draw)| !draw); // Stable, so the weakest of each come first
        let mut before = 0.0;
        combos
            .into_iter()
            .map(|(i, _, draw)| {
                let ranked = (i, q[i], before / total, draw);
                before += self.range[i];
                ranked
            })
            .collect()
    }

    fn postflop(s: &Spot, q: f64, bluff: f64, draw: bool) -> Decision {
        use Decision::*;
        let n_opp = s.n_opp as f64;

        if s.owed == 0 {
            let frac = if s.street == 3 { 0.75 } else { 0.66 };
            let value = VALUE[s.street] / n_opp;
            let bluffs = value * frac / (1.0 + frac) * BLUFF_BOOST[s.street]; // Bluffs to value of size / (1 + size)
            return if q >= 1.0 - value || bluff < bluffs { s.pot_bet(frac) } else { Check };
        }

        // Defend the minimum defence frequency against the bet, split between everyone left to answer it
        let defend = (1.0 - (s.owed as f64 / s.pot as f64).min(1.0)).powf(1.0 / n_opp);
        let raise = defend * 0.2;

        if q >= 1.0 - raise || (draw && bluff < raise * 0.5) {
            return s.raise_to((s.current_bet + s.pot + s.owed) as f64);
        }

        if q >= 1.0 - defend || (draw && s.pot_odds <= 0.3) { Call } else { Fold }
    }
}

impl Bot for Gto {
    fn act(&mut self, v: &View, _chance: &mut dyn Chance) -> (Kind, i64) {
        self.tracker.observe(v);
        let s = Spot::new(v, &self.tracker);
        let mine = COMBOS.iter().position(|&(a, b)| [a, b] == [s.cards[0].min(s.cards[1]), s.cards[0].max(s.cards[1])]).unwrap();

        // A new hand, or one where we've lost track of our range (we always play as it does, so only on a missed turn)
        if self.tracker.hand != self.hand || self.range[mine] == 0.0 {
            self.hand = self.tracker.hand;
            self.range = vec![1.0; COMBOS.len()];
        }

        let decision = if s.board.is_empty() {
            let above = self.above();
            let mut by_key = [None; 338];
            let mut decide = |key: usize| *by_key[key].get_or_insert_with(|| self.preflop(&s, v, key, above[key]));
            let chosen = decide(hand_key(&s.cards));
            let keep: Vec<bool> = COMBOS.iter().map(|&(a, b)| decide(hand_key(&[a, b])) == chosen).collect();
            self.range.iter_mut().zip(keep).for_each(|(w, keep)| *w *= keep as u8 as f64);
            chosen
        } else {
            let ranked = self.ranked(&s);
            let decisions: Vec<(usize, Decision)> = ranked.iter().map(|&(i, q, bluff, draw)| (i, Gto::postflop(&s, q, bluff, draw))).collect();
            let chosen = decisions.iter().find(|&&(i, _)| i == mine).unwrap().1;

            for (i, d) in decisions {
                if d != chosen {
                    self.range[i] = 0.0;
                }
            }

            chosen
        };

        let (kind, amount) = s.to_action(decision);
        self.tracker.acted(kind, amount, v);
        (kind, amount)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::{make, Dice};
    use crate::game::{Match, Rng, Rules};

    #[test]
    fn plays_legally_against_the_others() {
        for seed in 0..60 {
            let n = 2 + seed as usize % 7;
            let mut dice = Dice(Rng::new(seed));
            let names = ["gto", "lean", "call", "maniac", "gto", "bayes_reader", "folder", "gto"];
            let mut bots: Vec<Box<dyn Bot>> = (0..n).map(|i| make(names[i], &mut dice).unwrap()).collect();
            let mut game = Match::new(n, Rules::default(), seed);

            while !game.done() {
                game.start_hand(None);

                while let Some(seat) = game.to_act {
                    let (kind, amount) = bots[seat].act(&View::of(&game, seat), &mut dice);
                    assert!(!game.act(kind, amount) || names[seat] != "gto", "seed {seed}: gto played {kind:?} {amount}");
                }
            }
        }
    }

    #[test]
    fn shares_and_equities() {
        assert!(push_share(0.15, 5.0) > push_share(0.15, 10.0) && push_share(0.5, 2.0) <= 1.0);
        let aces = hand_key(&[48, 49]);
        assert!(equity_vs_top(aces, 0.05) > 0.75 && equity_vs_top(aces, 0.05) < equity_vs_top(aces, 1.0));
    }
}
