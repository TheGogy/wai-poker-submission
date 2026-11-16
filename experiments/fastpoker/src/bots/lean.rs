// experiments/shallow/lean.py: push or fold when short, open by hand and position, and otherwise weigh Monte Carlo equity
// against the opponents' ranges with the price

use super::ranges::{hand_rank, position, postflop_commit_eq, preflop_commit_threshold, range_center};
use super::spot::{Decision, Spot};
use super::tracker::Tracker;
use super::{Bot, Chance, View};
use crate::game::Kind;

#[derive(Default)]
pub struct Lean {
    tracker: Tracker,
}

#[allow(clippy::too_many_arguments)] // As lean.py's decide
fn decide(s: &Spot, tracker: &Tracker, chance: &mut dyn Chance, n: usize, pos: f64, hr: f64, bbs: f64, eq: f64) -> Decision {
    use Decision::*;
    let n_f = n as f64;
    let commit = |frac: f64| postflop_commit_eq(frac, n, 0.50, 0.565, 0.015);
    let bb = s.big_blind as f64;

    if s.board.is_empty() && s.current_bet <= s.big_blind + 1 {
        // Nobody has raised. Short: shove wider the shorter we are and the later our position
        if bbs <= 12.0 && !s.can_check {
            return if hr >= 0.30 + 0.02 * bbs - 0.08 * pos { AllIn } else { Fold };
        }

        // Open, stealing with far more late and heads-up
        if hr >= 0.55 - 0.18 * pos - 0.12 * (n == 1) as u8 as f64 {
            return s.raise_to(bb * (2.5 + tracker.limpers as f64));
        }

        return Check;
    }

    if s.board.is_empty() {
        // Re-raise the best hands, unless that's all in too light
        if hr >= if s.current_bet < 4 * s.big_blind { 0.72 } else { 0.84 } {
            let d = s.raise_to((s.current_bet * 3) as f64);

            if d != AllIn || hr >= preflop_commit_threshold(bbs) {
                return d;
            }
        }

        if hr < 0.45 {
            return Fold;
        }

        // Short: shove over the raise when our equity against their range beats the price
        if bbs <= 12.0 {
            return if eq >= s.stack as f64 / (s.pot + 2 * s.stack - s.owed) as f64 + 0.02 { AllIn } else { Fold };
        }

        // Call wider in position
        return if eq >= s.pot_odds + 0.015 + 0.03 * (n_f - 1.0) - 0.03 * pos { Call } else { Fold };
    }

    let frac = (s.owed as f64 / (s.stack + s.bet).max(1) as f64).min(1.0);

    // Raise or bet a strong hand big, unless it's all in and we're not that strong
    if eq >= 0.72 + 0.03 * (n_f - 1.0) {
        let d = s.raise_to((s.current_bet + s.pot + s.owed) as f64);

        if d != AllIn || eq >= commit(1.0) {
            return d;
        }
    }

    // Call when our equity beats the price, and the share of our stack it risks
    if s.owed > 0 {
        let need = (s.pot_odds + 0.03 + 0.02 * (n_f - 1.0)).max(if frac >= 0.15 { commit(frac) } else { 0.0 });
        return if eq >= need { Call } else { Fold };
    }

    // Value bet, or stab heads-up
    if eq >= 0.60 + 0.04 * (n_f - 1.0) || (n == 1 && eq >= 0.30 && chance.random() < 0.7) {
        return s.raise_to(s.pot as f64 * 0.6);
    }

    Check
}

impl Bot for Lean {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        self.tracker.observe(v);
        let s = Spot::new(v, &self.tracker);
        let opps: Vec<usize> = (0..v.players.len()).filter(|&i| !v.players[i].folded && i != s.seat).collect();
        let centers: Vec<f64> = opps.iter().map(|&i| range_center(&self.tracker.log, i, 0.5, 0.45)).collect();
        let eq = chance.equity(&s.cards, &s.board, &centers, &vec![0.5; opps.len()], 900, None);
        let d = decide(&s, &self.tracker, chance, opps.len().max(1), position(&v.players, s.seat), hand_rank(&s.cards), s.stack as f64 / s.big_blind as f64, eq);
        let (kind, amount) = s.to_action(d);
        self.tracker.acted(kind, amount, v);
        (kind, amount)
    }
}
