// experiments/shallow/ranger_reads.py: equity against the range each opponent's actions this hand put it on, and calls,
// raises and folds by how much of our stack it would commit, with each opponent's fold, call and raise rates shifting
// its range and deciding when to bluff. Without reads it's ranger.py, which plays as ranger_reads does against
// opponents it has no stats on. And hybrid.py, which plays rulebook_reads preflop and ranger_reads for the rest.

use super::ranges::{board_texture, draw_class, hand_rank, has_ace_blocker, position, postflop_commit_eq, preflop_commit_threshold, range_center, BAND, INFO};
use super::rulebook::Rules;
use super::spot::{Decision, Spot};
use super::tables::{BARREL_FOLD_GATE, COMMIT_FLOOR, COMMIT_STACKOFF, MC_SIMS, OPEN_BASE, SURVIVAL_TAX, THREEBET_VALUE};
use super::tracker::{Act, Tracker};
use super::{Bot, Chance, View};
use crate::game::Kind;

pub struct Ranger {
    tracker: Tracker,
    reads: bool,
}

impl Ranger {
    pub fn new(reads: bool) -> Ranger {
        Ranger { tracker: Tracker::default(), reads }
    }
}

impl Bot for Ranger {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        self.tracker.observe(v);
        let s = Spot::new(v, &self.tracker);
        let (kind, amount) = s.to_action(decide(&s, v, &self.tracker, self.reads, chance));
        self.tracker.acted(kind, amount, v);
        (kind, amount)
    }
}

// rulebook_reads and ranger_reads, on one tracker
pub struct Hybrid {
    tracker: Tracker,
    rules: Rules,
}

impl Default for Hybrid {
    fn default() -> Hybrid {
        Hybrid { tracker: Tracker::default(), rules: Rules::reads(true) }
    }
}

impl Bot for Hybrid {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        let (me, bb) = (v.my(), v.big_blind as f64);
        let owed = v.to_call() as f64;
        // As ranger reads them: 12bb or less is push or fold, and a bet of 22% of our stack or 25bb is a big one
        let short = me.stack as f64 <= 12.0 * bb;
        let facing_big = owed >= 0.22 * (me.stack + me.bet) as f64 || owed >= 25.0 * bb;
        self.tracker.observe(v);
        let s = Spot::new(v, &self.tracker);
        let decision = if !v.board.is_empty() || short || facing_big {
            decide(&s, v, &self.tracker, true, chance)
        } else {
            self.rules.decide(&s, &self.tracker, chance)
        };
        let (kind, amount) = s.to_action(decision);
        self.tracker.acted(kind, amount, v);
        (kind, amount)
    }
}

// ---- Opponents, which without reads are all alike

struct Reads<'a> {
    tracker: &'a Tracker,
    on: bool,
}

impl Reads<'_> {
    fn fold_rate(&self, seat: usize) -> Option<f64> {
        let k = self.tracker.stats(seat).kinds;
        let denom = k[Act::Fold as usize] + k[Act::Call as usize] + k[Act::Raise as usize];
        (self.on && denom >= 4).then(|| k[Act::Fold as usize] as f64 / denom as f64)
    }

    // How often it calls rather than folds
    fn station_score(&self, seat: usize) -> f64 {
        let k = self.tracker.stats(seat).kinds;
        let denom = k[Act::Fold as usize] + k[Act::Call as usize];
        if self.on && denom >= 3 { k[Act::Call as usize] as f64 / denom as f64 } else { 0.45 }
    }

    fn aggression(&self, seat: usize) -> f64 {
        let k = self.tracker.stats(seat).kinds;
        let denom = k[Act::Call as usize] + k[Act::Check as usize] + k[Act::Raise as usize];
        if self.on && denom >= 4 { k[Act::Raise as usize] as f64 / denom as f64 } else { 0.5 }
    }

    // A loose player's range is wider than its actions this hand alone say: the top vpip (or pfr, if it raised) of hands
    fn center(&self, seat: usize) -> f64 {
        let c = range_center(&self.tracker.log, seat, self.aggression(seat), self.station_score(seat));
        let st = self.tracker.stats(seat);

        if !self.on || st.vpip_opp < 10 {
            return c;
        }

        let raised = self.tracker.log.iter().any(|&(who, kind, _)| who == seat && kind == Act::Raise);
        let share = if raised { st.pfr } else { st.vpip } as f64 / st.vpip_opp as f64;
        c.min(INFO.score[1325.min((share * 1326.0) as usize)] + BAND)
    }
}

struct Context {
    pos: f64,
    n_opp: usize,
    combined_fold: f64, // Chance every opponent still in folds
    station: f64,       // The station score of the opponent most likely to call
    centers: Vec<f64>,
    aggs: Vec<f64>,
    max_bet: i64,
    eff_bb: f64,
}

fn decide(s: &Spot, v: &View, tracker: &Tracker, reads: bool, chance: &mut dyn Chance) -> Decision {
    let r = Reads { tracker, on: reads };
    let contesting: Vec<usize> = (0..v.players.len()).filter(|&i| !v.players[i].folded && i != s.seat).collect();
    let ctx = Context {
        pos: position(&v.players, s.seat),
        n_opp: contesting.len().max(1),
        combined_fold: contesting.iter().fold(1.0, |cf, &seat| cf * r.fold_rate(seat).unwrap_or(0.42)),
        station: contesting.iter().map(|&seat| r.station_score(seat)).fold(0.45, f64::max),
        centers: contesting.iter().map(|&seat| r.center(seat)).collect(),
        aggs: contesting.iter().map(|&seat| r.aggression(seat)).collect(),
        max_bet: s.stack + s.bet,
        eff_bb: s.stack as f64 / s.big_blind as f64,
    };

    if s.street == 0 { preflop(s, &ctx, tracker, chance) } else { postflop(s, &ctx, chance) }
}

fn equity(s: &Spot, ctx: &Context, chance: &mut dyn Chance) -> f64 {
    chance.equity(&s.cards, &s.board, &ctx.centers, &ctx.aggs, MC_SIMS, None)
}

fn preflop(s: &Spot, ctx: &Context, tracker: &Tracker, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    let hr = hand_rank(&s.cards);
    let (bb, pos, pot, owed) = (s.big_blind, ctx.pos, s.pot, s.owed);
    let cur = if s.current_bet != 0 { s.current_bet } else { s.big_blind };
    let (max_bet, eff_bb, cf, n_opp) = (ctx.max_bet, ctx.eff_bb, ctx.combined_fold, ctx.n_opp);
    let raised = cur > bb + 1;

    let fold_widen = if cf > 0.50 { 0.07 } else { 0.0 };
    let open_thr = OPEN_BASE - 0.13 * pos - fold_widen + 0.014 * n_opp.saturating_sub(3) as f64;

    if eff_bb <= 12.0 && !s.can_check {
        if !raised {
            // Wider the shorter we are: about the top 13% from early at 12bb, over half the hands on the button at 5bb
            return if hr >= 0.30 + 0.02 * eff_bb - 0.08 * pos { AllIn } else { Fold };
        }
        // Shove over a raise when our equity against their range beats the price of getting it all in
        let eq = equity(s, ctx, chance);
        return if eq >= s.stack as f64 / (pot + 2 * s.stack - owed) as f64 + 0.02 { AllIn } else { Fold };
    }

    if !raised {
        if hr >= open_thr {
            let size = if eff_bb > 25.0 { 2.5 } else { 2.2 };
            return s.raise_to(((bb as f64 * size + (bb * tracker.limpers as i64) as f64) as i64) as f64);
        }
        if s.can_check {
            return Check;
        }
        return if hr >= 0.45 && owed as f64 <= 0.6 * bb as f64 { Call } else { Fold };
    }

    let po = if owed > 0 { owed as f64 / (pot + owed) as f64 } else { 0.0 };
    let commit_bb = owed.min(max_bet) as f64 / bb as f64;
    let facing_big = owed as f64 >= 0.22 * max_bet as f64 || commit_bb >= 25.0;

    let value_thr = if cur < 4 * bb { 0.72 } else { THREEBET_VALUE };
    if hr >= value_thr {
        let agg = s.raise_to(if cur < 4 * bb { (cur * 3) as f64 } else { ((cur as f64 * 2.3) as i64) as f64 });
        if !(agg == AllIn && hr < preflop_commit_threshold(eff_bb)) {
            return agg;
        }
    }

    if !facing_big && eff_bb > 22.0 && cf > 0.52 && (0.45..value_thr).contains(&hr) && has_ace_blocker(&s.cards) && chance.random() < 0.34 {
        return s.raise_to((cur * 3) as f64);
    }

    if facing_big {
        if hr < 0.48 {
            return Fold;
        }
        let eqp = equity(s, ctx, chance);
        let margin = 0.015 + 0.03 * n_opp.saturating_sub(1) as f64 + 0.02 * ((commit_bb - 25.0) / 75.0).max(0.0);
        return if eqp >= po + margin { Call } else { Fold };
    }

    let call_thr = 0.48f64.max(po + 0.04) - 0.06 * pos;
    if hr >= call_thr && owed as f64 <= 0.18 * max_bet as f64 { Call } else { Fold } // A check when that's free
}

fn postflop(s: &Spot, ctx: &Context, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    let (pot, owed, cur) = (s.pot as f64, s.owed as f64, s.current_bet as f64);
    let (pos, stt, n_opp, cf) = (ctx.pos, ctx.station, ctx.n_opp, ctx.combined_fold);
    let extra = n_opp.saturating_sub(1) as f64;
    let is_river = s.street == 3;

    let eq = equity(s, ctx, chance);
    let tex = board_texture(&s.board);
    let dr = draw_class(&s.cards, &s.board);
    let eff = ctx.max_bet.max(1) as f64;
    let commit_eq = |frac: f64| postflop_commit_eq(frac, n_opp, COMMIT_FLOOR, COMMIT_STACKOFF, SURVIVAL_TAX);

    if s.owed > 0 {
        let po = owed / (pot + owed);
        let commit_frac = owed.min(eff) / eff;
        let danger = tex.paired || tex.monotone || (tex.connected && s.board.len() >= 4);
        let haircut = if danger && n_opp >= 2 && commit_frac >= 0.3 && eq < 0.85 { 0.06 } else { 0.0 };
        let need = (po + 0.03 + 0.02 * extra).max(if commit_frac >= 0.15 { commit_eq(commit_frac) + haircut } else { 0.0 });

        if eq >= 0.72 + 0.03 * extra {
            let agg = s.raise_to(cur + (((0.85 + 0.30 * stt) * (pot + owed)) as i64) as f64);
            if agg == AllIn && eq < commit_eq(1.0) {
                return if eq >= need { Call } else { Fold };
            }
            return agg;
        }

        if !is_river && n_opp == 1 && cf >= 0.42 && (dr.nut_fd || dr.combo || (dr.oesd && dr.over >= 1)) && eq >= 0.34 && chance.random() < 0.55 {
            let agg = s.raise_to(cur + ((0.7 * (pot + owed)) as i64) as f64);
            if agg != AllIn {
                return agg;
            }
        }

        if eq >= need {
            return Call;
        }
        if owed <= 0.08 * pot && eq >= 0.28 && commit_frac < 0.15 {
            return Call;
        }
        if n_opp == 1 && cf > 0.55 && commit_frac < 0.4 && eq < po && has_ace_blocker(&s.cards) && chance.random() < 0.30 {
            let agg = s.raise_to(cur + ((0.7 * (pot + owed)) as i64) as f64);
            if agg != AllIn {
                return agg;
            }
        }
        return Fold;
    }

    let value_thr = 0.60 + 0.04 * extra;
    if eq >= value_thr {
        let mut frac = if tex.wet || stt > 0.6 { 1.1f64.min(0.66 + 0.22 * stt) } else { 0.50 + 0.10 * stt };
        if is_river && eq >= 0.85 && stt > 0.6 && n_opp == 1 {
            frac = 1.25;
        }
        return s.raise_to(((pot * frac) as i64) as f64);
    }

    if is_river && n_opp == 1 && stt > 0.60 && (0.54..value_thr).contains(&eq) {
        return s.raise_to(((pot * 0.45) as i64) as f64);
    }

    if !is_river && n_opp == 1 {
        let has_draw = dr.fd || dr.oesd || dr.gut || dr.over >= 2 || dr.bdfd;
        let range_adv = tex.high && pos > 0.55;
        let ev_bluff = cf * pot - (1.0 - cf) * pot * (0.55 + 0.10 * pos);
        if (has_draw || range_adv) && (ev_bluff > 0.0 || eq >= 0.38) && cf >= BARREL_FOLD_GATE && chance.random() < 0.66 {
            return s.raise_to(((pot * (0.5 + 0.1 * pos)) as i64) as f64);
        }
    }

    if is_river && n_opp == 1 && cf > 0.58 && eq < 0.30 && has_ace_blocker(&s.cards) && cf * pot - (1.0 - cf) * (pot * 0.6) > 0.0 && chance.random() < 0.55 {
        return s.raise_to(((pot * 0.6) as i64) as f64);
    }

    Check
}
