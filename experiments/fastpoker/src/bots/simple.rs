// examples/*.py, experiments/pool's opponents (noisy.py's blurred archetypes, wild, shifter, counter and trapper), and
// experiments/shallow/simple.py

use super::ranges::{hand_key, parse_hand, rank, suit, INFO};
use super::rulebook::Rulebook;
use super::{Blind, Bot, Chance, View};
use crate::eval::evaluate;
use crate::game::Kind;

pub struct Example {
    name: &'static str,
    tiers: Vec<usize>, // The hands it goes all in with, for the bots that play a chart
}

const PHIL_HELLMUTH: &[&str] = &["AA", "KK", "AKs", "QQ", "AK", "JJ", "TT", "99", "88", "77", "AQs", "AQ"];
const REAL_PLAY_STATISTICS: &[&str] = &["AA", "KK", "QQ", "JJ", "AKs", "AQs", "TT", "AK", "AJs", "KQs", "99", "ATs", "AQ", "KJs", "88", "KTs", "QJs"];
const SKLANSKY_AND_MALMUTH: &[&str] = &["AA", "AKs", "KK", "QQ", "JJ", "AK", "AQs", "AJs", "KQs", "TT", "AQ", "ATs", "KJs", "QJs", "JTs", "99"];

impl Example {
    pub fn new(name: &str) -> Option<Example> {
        let name = super::NAMES.iter().copied().find(|&n| n == name)?;
        let chart: &[&str] = match name {
            "phil_hellmuth" => PHIL_HELLMUTH,
            "real_play_statistics" => REAL_PLAY_STATISTICS,
            "sklansky_and_malmuth" => SKLANSKY_AND_MALMUTH,
            "bill_chen" | "call" | "call_preflop" | "call_when_big_blind" | "call_when_blind" | "default" | "go_all_in"
            | "go_all_in_on_ace" | "go_all_in_on_pair" | "raise_by_big_blind_unless_raised" | "raise_by_half_of_stack"
            | "raise_by_pot" | "raise_by_pot_when_biggest_stack" => &[],
            _ => return None,
        };
        Some(Example { name, tiers: chart.iter().map(|hand| parse_hand(hand)).collect() })
    }
}

// examples/bill_chen.py's chen_score
pub fn chen_score(hole: &[u8; 2]) -> f64 {
    let (high, low) = if rank(hole[0]) >= rank(hole[1]) { (hole[0], hole[1]) } else { (hole[1], hole[0]) };
    let points = |card: u8| match rank(card) {
        12 => 10.0,
        11 => 8.0,
        10 => 7.0,
        9 => 6.0,
        r => (r as f64 + 2.0) / 2.0,
    };

    if rank(high) == rank(low) {
        return if rank(high) == 3 { 6.0 } else { (points(high) * 2.0).max(5.0) };
    }

    let gap = rank(high) as i32 - rank(low) as i32 - 1;
    let mut score = points(high) - match gap { 0 => 0.0, 1 => 1.0, 2 => 2.0, 3 => 4.0, _ => 5.0 };

    if suit(high) == suit(low) {
        score += 2.0;
    }

    if gap <= 1 && rank(high) < 10 {
        score += 1.0; // Close together, below a queen
    }

    score
}

impl Bot for Example {
    fn act(&mut self, v: &View, _: &mut dyn Chance) -> (Kind, i64) {
        let me = v.my();
        let to_call = v.to_call();
        let left = me.stack - to_call;
        let check_or = |kind: Kind| if to_call == 0 { (Kind::Check, 0) } else { (kind, 0) };
        let big_blinds = (me.stack + me.bet) as f64 / v.big_blind as f64;

        // Whether it raises, and by how much, for the bots that raise; the rest return straight away
        let raise_by = match self.name {
            "call" => return check_or(Kind::Call),
            "default" => return check_or(Kind::Fold),
            "call_preflop" => return if to_call == 0 { (Kind::Check, 0) } else if v.board.is_empty() { (Kind::Call, 0) } else { (Kind::Fold, 0) },
            "call_when_big_blind" => return check_or(if me.blind == Some(Blind::Big) { Kind::Call } else { Kind::Fold }),
            "call_when_blind" => return check_or(if me.blind.is_some() { Kind::Call } else { Kind::Fold }),
            "go_all_in" => Some(left),
            "go_all_in_on_ace" => v.hole.iter().any(|&c| rank(c) == 12).then_some(left),
            "go_all_in_on_pair" => (rank(v.hole[0]) == rank(v.hole[1])).then_some(left),
            "bill_chen" => (big_blinds < 10.0 || chen_score(&v.hole) >= 9.0).then_some(left),
            "phil_hellmuth" | "real_play_statistics" | "sklansky_and_malmuth" => (big_blinds < 10.0 || self.tiers.contains(&hand_key(&v.hole))).then_some(left),
            "raise_by_big_blind_unless_raised" => (v.current_bet() <= v.big_blind).then(|| v.big_blind.max(v.min_raise).min(left)),
            "raise_by_half_of_stack" => Some((left / 2).max(v.min_raise).min(left)),
            "raise_by_pot" => Some((v.pot + to_call).max(v.min_raise).min(left)),
            "raise_by_pot_when_biggest_stack" => {
                let biggest = v.players.iter().map(|p| p.stack + p.bet).max().unwrap();
                (me.stack + me.bet >= biggest).then(|| (v.pot + to_call).max(v.min_raise).min(left))
            }
            _ => unreachable!(),
        };

        match raise_by {
            None => check_or(Kind::Fold),
            // A raise would only be a call, as calling takes everything we have, or nobody left has chips to call more
            Some(_) if left <= 0 || !v.can_be_called() => check_or(Kind::Call),
            Some(amount) => (Kind::Raise, amount),
        }
    }
}

// pool/noisy.py: an archetype's share of hands to play and chance to raise in each context, each jittered when it's
// made, a blur on its read of its own hand, and a chance it acts at random
pub struct Noisy {
    plays: [(f64, f64); 4], // pre, pre_raised, post, post_bet
    size: Option<f64>,
    blur: f64,
    wild: f64,
}

impl Noisy {
    pub fn new(style: &str, chance: &mut dyn Chance) -> Noisy {
        let (styles, size) = match style {
            "folder" => ([(0.10, 0.30), (0.05, 0.30), (0.15, 0.30), (0.10, 0.20)], Some(0.75)),
            "caller" => ([(0.85, 0.03), (0.75, 0.02), (0.90, 0.05), (0.80, 0.03)], Some(0.50)),
            "maniac" => ([(0.80, 0.80), (0.50, 0.60), (0.90, 0.80), (0.40, 0.60)], Some(1.00)),
            "pusher" => ([(0.12, 1.00), (0.06, 1.00), (0.10, 1.00), (0.05, 1.00)], None),
            _ => panic!("No archetype {style}"),
        };
        let mut jitter = |x: f64| (x * chance.uniform(0.7, 1.3)).min(1.0);
        let plays = styles.map(|(play, raise)| (jitter(play), jitter(raise)));
        let blur = chance.uniform(0.05, 0.15);
        let wild = chance.uniform(0.02, 0.10);
        Noisy { plays, size, blur, wild }
    }
}

fn category(cards: &[u8]) -> u32 {
    evaluate(cards) >> 20
}

// Roughly the share of hands better than ours after the flop: what we make beyond the board, pair or better
fn made_share(hole: &[u8; 2], board: &[u8]) -> f64 {
    let mine = category(&[&hole[..], board].concat());

    if mine == category(board) {
        return 0.90; // Playing the board
    }

    match mine {
        1 => 0.45,
        2 => 0.15,
        _ => 0.05,
    }
}

impl Bot for Noisy {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        let owed = v.to_call();
        let (context, share) = if !v.board.is_empty() {
            (if owed > 0 { 3 } else { 2 }, made_share(&v.hole, &v.board))
        } else {
            (if v.current_bet() > v.big_blind { 1 } else { 0 }, INFO.key_stronger[hand_key(&v.hole)])
        };
        let (play, raise) = self.plays[context];

        let kind = if chance.random() < self.wild {
            [Kind::Fold, Kind::Call, Kind::Raise][chance.choice(3)]
        } else if share + chance.gauss(0.0, self.blur) > play {
            Kind::Fold
        } else if chance.random() < raise {
            Kind::Raise
        } else {
            Kind::Call
        };

        match kind {
            Kind::Raise => {
                let amount = match self.size {
                    None => v.my().stack,
                    Some(size) => (size * (v.pot + owed) as f64) as i64,
                };
                (Kind::Raise, amount.max(v.min_raise))
            }
            Kind::Call if owed > 0 => (Kind::Call, 0),
            _ => (if owed > 0 { Kind::Fold } else { Kind::Check }, 0),
        }
    }
}

// shallow/simple.py: Monte Carlo equity against random hands, then pot odds
pub struct Simple;

impl Bot for Simple {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        let (me, to_call) = (v.my(), v.to_call());
        let pot = v.pot.max(v.big_blind).max(1);
        let opponents = (0..v.players.len()).filter(|&i| i != v.me && !v.players[i].folded).count();

        if opponents == 0 {
            return if to_call == 0 { (Kind::Check, 0) } else { (Kind::Call, 0) };
        }

        let equity = chance.random_equity(&v.hole, &v.board, opponents, 3000);

        // Value raise: we expect to win much more than 1 / (players in the hand) of the pot
        if equity * (opponents + 1) as f64 >= 1.4 && me.stack > to_call {
            return (Kind::Raise, v.min_raise.max((pot as f64 * equity) as i64));
        }

        if to_call == 0 {
            (Kind::Check, 0)
        } else if equity >= to_call as f64 / (pot + to_call) as f64 {
            (Kind::Call, 0)
        } else {
            (Kind::Fold, 0)
        }
    }
}

// Calls, or checks when that's free
fn call(owed: i64) -> (Kind, i64) {
    (if owed > 0 { Kind::Call } else { Kind::Check }, 0)
}

fn fold(owed: i64) -> (Kind, i64) {
    (if owed > 0 { Kind::Fold } else { Kind::Check }, 0)
}

// pool/wild.py: folds, calls and raises at random, whatever its cards
pub struct Wild;

impl Bot for Wild {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        let owed = v.to_call();
        match chance.choice(3) {
            2 => {
                let r = chance.random();
                (Kind::Raise, v.min_raise.max((r * r * v.my().stack as f64) as i64))
            }
            1 => call(owed),
            _ => fold(owed),
        }
    }
}

// pool/shifter.py: one of the archetypes for 20 to 120 decisions, then another
pub struct Shifter {
    bots: Vec<Noisy>,
    style: usize,
    left: u32,
}

const STYLES: [&str; 4] = ["folder", "caller", "maniac", "pusher"];

impl Shifter {
    pub fn new(chance: &mut dyn Chance) -> Shifter {
        let bots = STYLES.iter().map(|style| Noisy::new(style, chance)).collect();
        let style = chance.choice(4);
        Shifter { bots, style, left: 20 + (chance.random() * 100.0) as u32 }
    }
}

impl Bot for Shifter {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        if self.left == 0 {
            self.style = chance.choice(4);
            self.left = 20 + (chance.random() * 100.0) as u32;
        }
        self.left -= 1;
        self.bots[self.style].act(v, chance)
    }
}

// pool/counter.py: rulebook until it has folded to most of the bets it faced lately, then a caller for a while
pub struct Counter {
    tight: Rulebook,
    sticky: Noisy,
    faced: Vec<bool>,
    left: u32,
}

const WINDOW: usize = 12;
const FOLDS: f64 = 0.6;
const STICKY: u32 = 40;

impl Counter {
    pub fn new(chance: &mut dyn Chance) -> Counter {
        Counter { tight: Rulebook::new(false), sticky: Noisy::new("caller", chance), faced: Vec::new(), left: 0 }
    }
}

impl Bot for Counter {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        if self.left > 0 {
            self.left -= 1;
            self.tight.act(v, chance); // So rulebook's tracker still sees every turn
            return self.sticky.act(v, chance);
        }

        let action = self.tight.act(v, chance);
        if v.to_call() > 0 {
            self.faced.push(action.0 == Kind::Fold);
            if self.faced.len() > WINDOW {
                self.faced.remove(0);
            }
            if self.faced.len() == WINDOW && self.faced.iter().filter(|&&f| f).count() as f64 > FOLDS * WINDOW as f64 {
                self.left = STICKY;
                self.faced.clear();
            }
        }
        action
    }
}

// pool/trapper.py: limps and calls its strong hands, bets them on the river, and bluffs some rivers
pub struct Trapper {
    plays: f64,
    bluff: f64,
}

impl Trapper {
    pub fn new(chance: &mut dyn Chance) -> Trapper {
        let plays = chance.uniform(0.25, 0.45);
        Trapper { plays, bluff: chance.uniform(0.05, 0.20) }
    }
}

impl Bot for Trapper {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        let current = v.current_bet();
        let (owed, pot, stack) = (v.to_call(), v.pot, v.my().stack);
        let bet = |amount: i64| (Kind::Raise, amount.max(v.min_raise));

        if v.board.is_empty() {
            let share = INFO.key_stronger[hand_key(&v.hole)];
            if share < 0.03 && current > v.big_blind {
                return bet(stack);
            }
            return if share < self.plays { call(owed) } else { fold(owed) };
        }

        let (share, river) = (made_share(&v.hole, &v.board), v.board.len() == 5);
        if share <= 0.15 {
            // Two pair or better
            if river {
                return bet(if share <= 0.05 { stack } else { pot });
            }
            if owed > 0 && chance.random() < 0.3 {
                return bet(2 * owed + pot);
            }
            return call(owed);
        }
        if share <= 0.45 {
            // A pair
            return if owed as f64 <= pot as f64 / 2.0 { call(owed) } else { fold(owed) };
        }
        if river && owed == 0 && chance.random() < self.bluff {
            return bet(pot);
        }
        fold(owed)
    }
}
