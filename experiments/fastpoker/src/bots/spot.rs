// experiments/common/spot.py: the decision at hand, and the bets that can be made from it

use super::ranges::{position_label, Label};
use super::tracker::Tracker;
use super::View;
use crate::game::Kind;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision {
    Fold,
    Check,
    Call,
    AllIn,
    Raise(i64), // The total to raise to
}

pub struct Spot {
    pub big_blind: i64,
    pub cards: [u8; 2],
    pub board: Vec<u8>,
    pub street: usize, // 0 preflop to 3 river
    pub pot: i64,
    pub stack: i64,
    pub bet: i64,
    pub current_bet: i64,
    pub owed: i64,
    pub can_check: bool,
    pub min_raise: i64, // The smallest total to raise to
    pub pot_odds: f64,
    pub seat: usize,
    pub n_active: usize,
    pub n_opp: usize,
    pub pos: Label,
    pub effective_stack: i64,
    pub spr: f64,
    pub bb_count: f64,
    pub villain_seat: Option<usize>, // The first opponent still in
    pub raiser_seat: Option<usize>, // The last opponent to raise preflop
}

impl Spot {
    pub fn new(view: &View, tracker: &Tracker) -> Spot {
        let players = &view.players;
        let me = view.my();
        let current_bet = view.current_bet();
        let owed = current_bet - me.bet;
        let seat = tracker.me;
        let board = tracker.board.clone();
        let opponents = players.iter().enumerate().filter(|&(i, p)| !p.folded && i != seat).map(|(_, p)| p.stack);

        Spot {
            big_blind: view.big_blind,
            cards: view.hole,
            street: match board.len() { 0 => 0, 3 => 1, 4 => 2, _ => 3 },
            board,
            pot: view.pot,
            stack: me.stack,
            bet: me.bet,
            current_bet,
            owed,
            can_check: owed == 0,
            min_raise: current_bet + view.min_raise,
            pot_odds: if view.pot + owed > 0 { owed as f64 / (view.pot + owed) as f64 } else { 0.0 },
            seat,
            n_active: players.iter().filter(|p| !p.folded).count(),
            n_opp: players.iter().filter(|p| !p.folded).count().saturating_sub(1).max(1),
            pos: position_label(seat, players),
            effective_stack: me.stack.min(opponents.max().unwrap_or(me.stack)),
            spr: me.stack as f64 / view.pot.max(1) as f64,
            bb_count: me.stack as f64 / view.big_blind as f64,
            villain_seat: (0..players.len()).find(|&i| i != seat && !players[i].folded),
            raiser_seat: tracker.preflop_raisers.iter().rev().copied().find(|&s| s != seat),
        }
    }

    pub fn raise_to(&self, target: f64) -> Decision {
        let target = target.max(self.min_raise as f64) as i64;
        if target - self.bet >= self.stack { Decision::AllIn } else { Decision::Raise(target) }
    }

    pub fn pot_bet(&self, frac: f64) -> Decision {
        self.raise_to(((self.pot as f64 * frac) as i64 + self.bet) as f64)
    }

    pub fn to_action(&self, decision: Decision) -> (Kind, i64) {
        match decision {
            Decision::Call => (Kind::Call, 0),
            Decision::Fold | Decision::Check => (if self.can_check { Kind::Check } else { Kind::Fold }, 0),
            Decision::AllIn => (Kind::Raise, self.stack.max(1)), // The engine caps it at what we have, or calls if it can't raise
            Decision::Raise(target) => (Kind::Raise, (target - self.current_bet).max(self.min_raise - self.current_bet)),
        }
    }
}
