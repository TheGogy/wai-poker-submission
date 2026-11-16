// experiments/common/tracker.py: rebuilds what the other players did between our turns from how the state changed, and
// keeps stats on each player by id. See there for what each stat is.

use super::{Blind, View};
use crate::game::Kind;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Fold,
    Check,
    Call,
    Raise,
}

// Contexts and kinds as archetypes.py counts them: "pre", "pre_raised", "post", "post_bet", and fold, check, call, raise, shove
pub const PRE: usize = 0;
pub const PRE_RAISED: usize = 1;
pub const POST: usize = 2;
pub const POST_BET: usize = 3;
pub const SHOVE: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub kinds: [u32; 4], // By Act
    pub vpip_opp: u32, // Also pfr_opp, which is the same
    pub vpip: u32,
    pub pfr: u32,
    pub three_bet: u32,
    pub fold_to_3bet: u32,
    pub fold_to_3bet_opp: u32,
    pub raise_bb: [f64; 2], // Big blinds raised by, summed, preflop and after
    pub aggression: u32,
    pub aggression_opp: u32,
    pub fold_to_bet: u32,
    pub fold_to_bet_opp: u32,
    pub context: [[u32; 5]; 4],
    pub order: Vec<(usize, usize)>, // The (context, kind) counts in the order they first came, as a Python dict keeps them
}

impl Stats {
    pub fn actions(&self) -> u32 {
        self.kinds.iter().sum()
    }

    pub fn get(&self, context: usize, kind: usize) -> u32 {
        self.context[context][kind]
    }

    fn add(&mut self, context: usize, kind: usize) {
        if self.context[context][kind] == 0 {
            self.order.push((context, kind));
        }

        self.context[context][kind] += 1;
    }
}

type Snapshot = (bool, i64, i64); // A player's (has folded, chips bet this street, chips in stack)

#[derive(Default)]
pub struct Tracker {
    by_id: HashMap<u64, Stats>,
    ids: Vec<u64>, // Each seat's id, this hand
    cards: Option<[u8; 2]>,
    left: Option<(i64, i64)>, // Our (stack, bet) after our last action, or None if we folded
    n: usize,
    bb: i64,
    pub me: usize,
    pub hand: u32, // Counts the hands we've been asked in
    street: usize, // Board cards, as Python counts it
    level: i64,
    prev: Vec<Snapshot>,
    pub board: Vec<u8>,
    pub preflop_raises: u32,
    pub preflop_raisers: Vec<usize>,
    pub limpers: u32,
    bet_last: bool,
    seen: Vec<usize>,
    vpip: Vec<usize>,
    pfr: Vec<usize>,
    pub log: Vec<(usize, Act, bool)>,
}

impl Tracker {
    pub fn stats(&self, seat: usize) -> &Stats {
        &self.by_id[&self.ids[seat]]
    }

    pub fn observe(&mut self, view: &View) {
        let players = &view.players;
        let n = players.len();
        self.me = view.me;
        self.bb = view.big_blind;
        let me = view.my();
        let mut cards = view.hole;
        cards.sort(); // A frozenset in Python
        let street = view.board.len();
        let now: Vec<Snapshot> = players.iter().map(|p| (p.folded, p.bet, p.stack)).collect();

        if n != self.n {
            self.n = n;
            self.cards = None;
        }

        let big = players.iter().position(|p| p.blind == Some(Blind::Big)).unwrap_or(self.me);
        // The same cards can be dealt twice running, so a hand is also new if we aren't where our last action left us
        let same_hand = self.cards == Some(cards)
            && street >= self.street
            && self.left.is_some_and(|(stack, bet)| me.stack == stack && me.bet == if street == self.street { bet } else { 0 });

        if !same_hand {
            if self.cards.is_some() && self.bet_last && self.street != 5 {
                // We bet, and the hand ended before the next street, so everyone left folded to it
                for seat in 0..self.prev.len() {
                    let (folded, _, stack) = self.prev[seat];

                    if seat != self.me && !folded && stack > 0 {
                        self.record(seat, Act::Fold, true, self.street == 0, false, 0.0);
                    }
                }
            }

            self.ids = players.iter().map(|p| p.id).collect();

            for &id in &self.ids {
                self.by_id.entry(id).or_default();
            }

            self.new_hand(cards);
            let before: Vec<Snapshot> = now
                .iter()
                .zip(posted(view))
                .map(|(&(_, bet, stack), posted)| (false, posted, stack + bet - posted))
                .collect();
            let level = before.iter().map(|s| s.1).max().unwrap();
            let order = self.from((big + 1) % n, None);
            self.replay(&order, &before, &now, level, true);
        } else if street != self.street {
            // What left a stack beyond its bet on this street went into the last one. A player who ended it short of
            // the bet, and not all in, folded there; any other fold was on this street.
            let done: Vec<Snapshot> = self.prev.iter().zip(&now).map(|(&(_, bet, stack), &(f, b, s))| (f, bet + (stack - s - b).max(0), s)).collect();
            let top = done.iter().map(|s| s.1).max().unwrap();
            let done: Vec<Snapshot> = self.prev.iter().zip(&done).map(|(&(was, _, _), &(f, b, s))| (was || (f && b < top && s > 0), b, s)).collect();
            let order = self.from(self.me, Some(n));
            let prev = self.prev.clone();
            self.replay(&order, &prev, &done, self.level, self.street == 0);

            let small = players.iter().position(|p| p.blind == Some(Blind::Small)).unwrap_or(big);
            let first = if n == 2 { big } else { small }; // Heads-up the big blind acts first after the flop
            let order = self.from(first, None);
            let start: Vec<Snapshot> = done.iter().map(|&(f, _, s)| (f, 0, s)).collect();
            self.replay(&order, &start, &now, 0, false);
        } else {
            let order = self.from(self.me, Some(n));
            let prev = self.prev.clone();
            self.replay(&order, &prev, &now, self.level, street == 0);
        }

        self.board.retain(|card| view.board.contains(card));
        let new: Vec<u8> = view.board.iter().copied().filter(|card| !self.board.contains(card)).collect();
        self.board.extend(new);
        self.prev = now;
        self.street = street;
        self.bet_last = false;
    }

    // With our action, as a bet that everyone folds to ends the hand before we see them fold
    pub fn acted(&mut self, kind: Kind, amount: i64, view: &View) {
        let me = view.my();
        let owed = view.to_call();
        let put = match kind {
            Kind::Call => owed,
            Kind::Raise => owed + amount.max(view.min_raise),
            _ => 0,
        };
        self.bet_last = kind == Kind::Raise && put < me.stack;
        let put = put.min(me.stack);
        self.left = if kind == Kind::Fold { None } else { Some((me.stack - put, me.bet + put)) };
    }

    fn new_hand(&mut self, cards: [u8; 2]) {
        self.hand += 1;
        self.cards = Some(cards);
        self.board.clear();
        self.preflop_raises = 0;
        self.preflop_raisers.clear();
        self.limpers = 0;
        self.seen.clear();
        self.vpip.clear();
        self.pfr.clear();
        self.log.clear();
    }

    // Seats in acting order from first, up to (not including) us unless count says how many
    fn from(&self, first: usize, count: Option<usize>) -> Vec<usize> {
        let count = count.unwrap_or((self.me + self.n - first) % self.n);
        (0..count).map(|i| (first + i) % self.n).collect()
    }

    fn replay(&mut self, order: &[usize], before: &[Snapshot], after: &[Snapshot], mut level: i64, preflop: bool) {
        for &seat in order {
            let (was_folded, old, _) = before[seat];
            let (folded, new, stack) = after[seat];

            if was_folded {
                continue;
            }

            let facing = level > old;
            let mut size = 0.0;
            let kind = if folded {
                Act::Fold
            } else if new > level {
                size = (new - level) as f64 / self.bb as f64;
                level = new;
                Act::Raise
            } else if new > old {
                Act::Call
            } else if stack == 0 {
                continue; // All in, so it had nothing to decide
            } else {
                Act::Check
            };

            if preflop && kind == Act::Raise {
                self.preflop_raises += 1;
                self.preflop_raisers.push(seat);
            }

            if preflop && kind == Act::Call && self.preflop_raises == 0 {
                self.limpers += 1;
            }

            if seat != self.me {
                self.record(seat, kind, facing, preflop, stack == 0, size);
                self.log.push((seat, kind, stack == 0));
            }
        }

        self.level = level;
    }

    fn record(&mut self, seat: usize, kind: Act, facing: bool, preflop: bool, all_in: bool, size: f64) {
        let raise = kind == Act::Raise;
        let context = if preflop {
            if self.preflop_raises > raise as u32 { PRE_RAISED } else { PRE }
        } else if facing {
            POST_BET
        } else {
            POST
        };
        let stats = self.by_id.get_mut(&self.ids[seat]).unwrap();
        stats.kinds[kind as usize] += 1;
        stats.add(context, if raise && all_in { SHOVE } else { kind as usize });
        stats.raise_bb[!preflop as usize] += size;

        if kind != Act::Check {
            stats.aggression_opp += 1;
            stats.aggression += raise as u32;
        }

        if !preflop {
            if facing {
                stats.fold_to_bet_opp += 1;
                stats.fold_to_bet += (kind == Act::Fold) as u32;
            }
            return;
        }

        stats.three_bet += (raise && self.preflop_raises >= 2) as u32; // The count already has this raise

        if facing && self.pfr.contains(&seat) {
            stats.fold_to_3bet_opp += 1;
            stats.fold_to_3bet += (kind == Act::Fold) as u32;
        }

        if !self.seen.contains(&seat) {
            self.seen.push(seat);
            stats.vpip_opp += 1;
        }

        if matches!(kind, Act::Call | Act::Raise) && !self.vpip.contains(&seat) {
            self.vpip.push(seat);
            stats.vpip += 1;
        }

        if raise && !self.pfr.contains(&seat) {
            self.pfr.push(seat);
            stats.pfr += 1;
        }
    }
}

// The blinds each player put in, which aren't actions. A blind short of chips posts what it has.
fn posted(view: &View) -> Vec<i64> {
    view.players
        .iter()
        .map(|p| match p.blind {
            Some(Blind::Small) => view.small_blind.min(p.bet),
            Some(Blind::Big) => view.big_blind.min(p.bet),
            None => 0,
        })
        .collect()
}
