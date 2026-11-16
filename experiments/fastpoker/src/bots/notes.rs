// examples/player_notes.py and examples/exploiter.py, which keep notes on every player from the hand history, by id
// (a seat here). Both learn each finished hand in Bot::learn, and read this hand's actions from View::history.

use super::ranges::rank;
use super::simple::chen_score;
use super::{Blind, Bot, Chance, View};
use crate::eval::evaluate;
use crate::game::{HandRecord, Kind, Rng};
use std::sync::OnceLock;

// A player's notes, made on first use as Python's defaultdict does
pub(super) fn at<T: Default + Clone>(notes: &mut Vec<T>, id: usize) -> &mut T {
    if notes.len() <= id {
        notes.resize(id + 1, T::default());
    }

    &mut notes[id]
}

fn fold_or_check(to_call: i64) -> (Kind, i64) {
    (if to_call == 0 { Kind::Check } else { Kind::Fold }, 0)
}

#[derive(Clone, Default)]
struct Notes {
    hands: u32,
    vpip: u32,
    pfr: u32,
    raises: u32,
    calls: u32,
    won: u32,
}

// examples/player_notes.py
#[derive(Default)]
pub struct PlayerNotes {
    notes: Vec<Notes>,
    shown: Vec<Vec<(bool, [u8; 2])>>, // Hands shown down, and whether they raised preflop
}

// A pair, or two cards ten or higher
fn good(cards: &[u8; 2]) -> bool {
    rank(cards[0]) == rank(cards[1]) || rank(cards[0]).min(rank(cards[1])) >= 8
}

impl PlayerNotes {
    fn notes(&self, id: usize) -> Notes {
        self.notes.get(id).cloned().unwrap_or_default()
    }

    fn rate(&self, id: usize, stat: fn(&Notes) -> u32, prior: f64) -> f64 {
        let notes = self.notes(id);
        (stat(&notes) as f64 + prior * 5.0) / (notes.hands as f64 + 5.0)
    }

    fn bluffs(&self, id: usize) -> usize {
        self.shown.get(id).map_or(0, |shown| shown.iter().filter(|(raised, cards)| *raised && !good(cards)).count())
    }
}

impl Bot for PlayerNotes {
    fn learn(&mut self, record: &HandRecord) {
        for &(id, ..) in &record.players {
            let mine = || record.actions.iter().filter(move |action| action.0 == id);
            let preflop = |kind: Kind| mine().any(|action| action.1 == 0 && action.2 == kind);
            let after = |kind: Kind| mine().filter(|action| action.1 > 0 && action.2 == kind).count() as u32;
            let raised = preflop(Kind::Raise);
            let note = at(&mut self.notes, id);
            note.hands += 1;
            note.vpip += (preflop(Kind::Call) || raised) as u32;
            note.pfr += raised as u32;
            note.raises += after(Kind::Raise);
            note.calls += after(Kind::Call);
            note.won += record.won.iter().any(|&(who, _)| who == id) as u32;

            if let Some(&(_, cards)) = record.shown.iter().find(|&&(who, _)| who == id) {
                at(&mut self.shown, id).push((raised, cards));
            }
        }
    }

    fn act(&mut self, v: &View, _: &mut dyn Chance) -> (Kind, i64) {
        let to_call = v.to_call();
        let left = v.my().stack - to_call;
        let last_raise = v.history.iter().rfind(|action| action.2 == Kind::Raise);
        let raises = v.history.iter().filter(|action| action.2 == Kind::Raise).count();
        let paired = v.hole.iter().any(|&card| v.board.iter().any(|&on| rank(on) == rank(card))) || rank(v.hole[0]) == rank(v.hole[1]);
        let bet = |chips: i64| if left > 0 { (Kind::Raise, chips.max(v.min_raise).min(left)) } else { (Kind::Call, 0) };

        if v.board.is_empty() {
            if let Some(&(raiser, ..)) = last_raise {
                let tight = self.rate(raiser, |n| n.pfr, 0.15) < 0.1 && self.bluffs(raiser) == 0;

                if good(&v.hole) && !(tight && raises > 1) {
                    return (Kind::Call, 0);
                }

                return fold_or_check(to_call);
            }

            if good(&v.hole) {
                return bet(3 * v.big_blind);
            }

            // The button is the player before the small blind, or the small blind heads-up
            let n = v.players.len();
            let small = v.players.iter().position(|p| p.blind == Some(Blind::Small)).unwrap();
            let button = if n == 2 { small } else { (small + n - 1) % n };
            let mut blinds = v.players.iter().enumerate().filter(|&(index, p)| p.blind.is_some() && index != v.me);

            if button == v.me && blinds.all(|(_, p)| self.rate(p.id as usize, |n| n.vpip, 0.3) < 0.25) {
                return bet(3 * v.big_blind);
            }

            return fold_or_check(to_call);
        }

        if paired {
            return bet(v.pot / 2);
        }

        let bettor = match last_raise {
            Some(&(who, street, ..)) if street == v.board.len() - 2 => self.notes(who),
            _ => Notes::default(),
        };

        if to_call > 0 && bettor.raises + 1 > 2 * (bettor.calls + 1) && to_call * 3 <= v.pot {
            return (Kind::Call, 0);
        }

        fold_or_check(to_call)
    }
}

#[derive(Clone, Default)]
struct Stats {
    hands: u32,
    vpip: u32,
    pfr: u32,
    faced: u32, // Bets faced after the flop
    folded: u32,
}

// examples/exploiter.py
#[derive(Default)]
pub struct Exploiter {
    stats: Vec<Stats>,
}

impl Exploiter {
    fn rate(&self, id: usize, stat: fn(&Stats) -> u32, of: fn(&Stats) -> u32, prior: f64) -> f64 {
        let stats = self.stats.get(id).cloned().unwrap_or_default();
        (stat(&stats) as f64 + prior * 5.0) / (of(&stats) as f64 + 5.0)
    }

    // The share of starting hands they'd play like this
    fn width(&self, v: &View, id: usize) -> f64 {
        let preflop = |kind: Kind| v.history.iter().any(|action| action.0 == id && action.1 == 0 && action.2 == kind);
        let acted = v.history.iter().any(|action| action.0 == id && action.1 == 0);
        let share = if preflop(Kind::Raise) {
            self.rate(id, |s| s.pfr, |s| s.hands, 0.15)
        } else if preflop(Kind::Call) || !acted {
            self.rate(id, |s| s.vpip, |s| s.hands, 0.3)
        } else {
            1.0
        };
        let raises = v.history.iter().filter(|action| action.0 == id && action.2 == Kind::Raise && action.1 > 0).count();
        (share * 0.6f64.powf(raises as f64)).max(0.03)
    }
}

impl Bot for Exploiter {
    fn learn(&mut self, record: &HandRecord) {
        let (mut top, mut street) = (0, 0); // The biggest bet on this street so far

        for &(id, on, kind, bet, _) in &record.actions {
            if on != street {
                (top, street) = (0, on);
            }

            if street > 0 && top > 0 {
                let stats = at(&mut self.stats, id);
                stats.faced += 1;
                stats.folded += (kind == Kind::Fold) as u32;
            }

            top = top.max(bet);
        }

        for &(id, ..) in &record.players {
            let preflop = |kind: Kind| record.actions.iter().any(|action| action.0 == id && action.1 == 0 && action.2 == kind);
            let (called, raised) = (preflop(Kind::Call), preflop(Kind::Raise));
            let stats = at(&mut self.stats, id);
            stats.hands += 1;
            stats.vpip += (called || raised) as u32;
            stats.pfr += raised as u32;
        }
    }

    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        let me = v.my();
        let opponents: Vec<_> = v.players.iter().enumerate().filter(|&(index, p)| index != v.me && !p.folded).map(|(_, p)| p).collect();
        let to_call = v.to_call();
        let (left, pot) = (me.stack - to_call, v.pot);
        let widths: Vec<f64> = opponents.iter().map(|p| self.width(v, p.id as usize)).collect();
        let win = chance.ranked_equity(&v.hole, &v.board, &widths, 200);
        let calling = win * (pot + to_call) as f64 - to_call as f64;
        let can_raise = left > 0 && opponents.iter().any(|p| p.stack > 0);
        let mut folds = 1.0;

        for p in &opponents {
            let id = p.id as usize;
            let entered = !v.board.is_empty() || v.history.iter().any(|action| action.0 == id && matches!(action.2, Kind::Call | Kind::Raise));
            folds *= if entered { self.rate(id, |s| s.folded, |s| s.faced, 0.4) } else { 1.0 - self.rate(id, |s| s.vpip, |s| s.hands, 0.3) };
        }

        let size = if left < 2 * pot || me.stack < 12 * v.big_blind { left } else { ((0.75 * (pot + to_call) as f64) as i64).max(v.min_raise).min(left) };
        let raising = folds * pot as f64 + (1.0 - folds) * (0.85 * win * (pot + to_call + 2 * size) as f64 - to_call as f64 - size as f64);

        if can_raise && raising > calling.max(0.0) {
            return (Kind::Raise, size);
        }

        (if calling > 0.0 || to_call == 0 { Kind::Call } else { Kind::Fold }, 0)
    }
}

// exploiter.py's RANKED: every starting hand, best first by Chen's score, ties in the order itertools.combinations gives
fn ranked() -> &'static [[u8; 2]] {
    static RANKED: OnceLock<Vec<[u8; 2]>> = OnceLock::new();
    RANKED.get_or_init(|| {
        let mut hands: Vec<[u8; 2]> = (0..52).flat_map(|a| (a + 1..52).map(move |b| [a, b])).collect();
        hands.sort_by(|a, b| chen_score(b).total_cmp(&chen_score(a))); // Stable, as Python's sorted
        hands
    })
}

// exploiter.py's equity: each opponent holds a hand from the top `width` of RANKED, none of whose cards are dealt (after
// 50 tries it keeps the last, as there)
pub fn ranked_equity(rng: &mut Rng, hole: &[u8; 2], board: &[u8], widths: &[f64], sims: usize) -> f64 {
    let ranked = ranked();
    let mut wins = 0.0;

    for _ in 0..sims {
        let mut dead = hole.iter().chain(board).fold(0u64, |dead, &card| dead | 1 << card);
        let mut hands = Vec::with_capacity(widths.len());

        for &share in widths {
            let top = ((share * ranked.len() as f64) as usize).max(1);
            let mut pair = ranked[0];

            for _ in 0..50 {
                pair = ranked[rng.below(top)];

                if dead & (1 << pair[0] | 1 << pair[1]) == 0 {
                    break;
                }
            }

            hands.push(pair);
            dead |= 1 << pair[0] | 1 << pair[1];
        }

        let mut rest: Vec<u8> = (0..52).filter(|&card| dead >> card & 1 == 0).collect();
        let mut full = board.to_vec();

        for index in 0..5 - board.len() {
            let pick = index + rng.below(rest.len() - index);
            rest.swap(index, pick);
            full.push(rest[index]);
        }

        let ours = evaluate(&[&hole[..], &full].concat());
        let best = hands.iter().map(|hand| evaluate(&[&hand[..], &full].concat())).max().unwrap();
        wins += if ours > best { 1.0 } else if ours == best { 0.5 } else { 0.0 };
    }

    wins / sims as f64
}
