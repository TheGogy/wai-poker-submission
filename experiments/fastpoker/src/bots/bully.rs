// experiments/shallow/bully.py: a hand-tier chart preflop, and after the flop Monte Carlo equity against random hands
// sorted into monster, strong, medium, draw and air plays. It bluffs, c-bets and steals often, and bends that to each
// opponent's fold, call and raise rates once it has seen enough of them.

use super::hands::{count_overcards, has_flush_draw, has_made_flush, has_made_straight, has_overpair, has_set, has_straight_draw, has_two_pair_plus};
use super::ranges::{hand_key, parse_hand, suit, value, Label};
use super::spot::{Decision, Spot};
use super::tracker::{Act, Tracker};
use super::{Blind, Bot, Chance, View};
use crate::game::Kind;
use std::sync::LazyLock;

const HAND_TIERS: &[(f64, &[&str])] = &[
    (1.00, &["AA"]),
    (0.97, &["KK"]),
    (0.94, &["QQ"]),
    (0.91, &["AKs"]),
    (0.88, &["JJ"]),
    (0.85, &["AKo"]),
    (0.82, &["TT", "AQs"]),
    (0.79, &["AJs", "KQs"]),
    (0.76, &["99", "AQo"]),
    (0.73, &["ATs", "KJs", "QJs"]),
    (0.70, &["88", "KTs", "QTs", "JTs"]),
    (0.67, &["AJo", "A9s", "KQo"]),
    (0.64, &["77", "A8s", "K9s", "T9s"]),
    (0.61, &["A7s", "A5s", "KJo", "QJo"]),
    (0.58, &["66", "A6s", "A4s", "98s", "87s"]),
    (0.55, &["55", "A3s", "A2s", "76s", "KTo"]),
    (0.52, &["44", "K8s", "Q9s", "J9s", "T8s", "65s"]),
    (0.49, &["33", "22", "K7s", "K6s", "97s", "86s", "75s", "54s"]),
    (0.43, &["ATo", "QTo", "JTo", "K5s", "K4s", "K3s", "K2s"]),
    (0.37, &["Q8s", "J8s", "T7s", "96s", "85s", "74s", "64s", "53s"]),
    (0.31, &["A9o", "A8o", "Q7s", "Q6s", "43s"]),
    (0.25, &["A7o", "A6o", "A5o", "K9o", "J7s", "T6s", "95s", "84s", "63s", "52s"]),
    (0.19, &["A4o", "A3o", "A2o", "K8o", "Q9o", "J9o", "T9o"]),
    (0.13, &["K7o", "K6o", "Q8o", "J8o", "T8o", "98o", "87o", "76o", "65o"]),
];

static TIERS: LazyLock<[f64; 338]> = LazyLock::new(|| {
    let mut tiers = [0.0; 338];
    for &(score, hands) in HAND_TIERS {
        hands.iter().for_each(|hand| tiers[parse_hand(hand)] = score);
    }
    tiers
});

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Early,
    Middle,
    Late,
    Blinds,
}

#[derive(Default)]
pub struct Bully {
    tracker: Tracker,
    last_hand: u32,
    cbet: bool,                      // Whether we've c-bet this hand
    raises: u32,                     // Our raises this hand
    checked: Option<(u32, usize)>, // The (hand, street) we last checked on
}

struct Profile {
    vpip: f64,
    agg: f64,  // Raises per call
    fold: f64, // Folds, out of folds, calls and raises
    three_bet: f64,
    conf: f64, // From 0 to 1, by how many hands we've seen it play, full at 40
}

fn profile(tracker: &Tracker, seat: usize) -> Profile {
    let st = tracker.stats(seat);
    let k = |act: Act| st.kinds[act as usize] as f64;
    let hands = st.vpip_opp.max(1) as f64;
    Profile {
        vpip: st.vpip as f64 / hands,
        agg: k(Act::Raise) / k(Act::Call).max(1.0),
        fold: k(Act::Fold) / (k(Act::Fold) + k(Act::Call) + k(Act::Raise)).max(1.0),
        three_bet: st.three_bet as f64 / hands,
        conf: (hands / 40.0).min(1.0),
    }
}

#[derive(Default)]
struct Adj {
    bluff_more: f64,
    cbet_light: f64,
    value_thin: f64,
    bluff_less: f64,
    steal_more: f64,
    respect_raises: f64,
    trap_more: f64,
    call_down: f64,
    value_wider: f64,
}

fn exploits(v: &Profile) -> Adj {
    let mut adj = Adj::default();
    let conf = v.conf;

    if conf < 0.15 {
        // The field it was tuned on folds 46% of the time
        return Adj { bluff_more: 0.08, cbet_light: 0.05, ..adj };
    }
    if v.fold > 0.40 && conf > 0.2 {
        adj.bluff_more = (v.fold - 0.35) * conf * 0.6;
    }
    if v.fold < 0.25 && conf > 0.25 {
        adj.value_thin = (0.30 - v.fold) * conf;
        adj.bluff_less = (0.30 - v.fold) * conf * 1.5;
    }
    if v.agg < 1.0 && conf > 0.25 {
        adj.steal_more = (1.2 - v.agg) * conf * 0.4;
        adj.respect_raises = 0.2f64.min((1.0 - v.agg) * conf * 0.3);
    }
    if v.agg > 2.5 && conf > 0.25 {
        adj.trap_more = 0.35f64.min((v.agg - 2.0) * conf * 0.12);
        adj.call_down = 0.12f64.min((v.agg - 2.0) * conf * 0.04);
    }
    if v.vpip > 0.45 && conf > 0.25 {
        adj.value_wider = (v.vpip - 0.35) * conf * 0.4;
    }
    if v.vpip < 0.20 && conf > 0.25 {
        adj.steal_more = adj.steal_more.max(0.25 * conf);
        adj.respect_raises = adj.respect_raises.max(0.15 * conf);
    }
    adj
}

// Whether we act last after the flop
fn in_position(v: &View, me: usize) -> bool {
    let n = v.players.len();
    let sb = v.players.iter().position(|p| p.blind == Some(Blind::Small)).unwrap_or(0);
    let button = if n == 2 { sb } else { (sb + n - 1) % n };
    let order = |i: usize| (i + 2 * n - button - 1) % n;
    (0..n).all(|i| v.players[i].folded || i == me || order(i) < order(me))
}

// The spot, as bully.py's BullySpot has it
struct Ctx<'a> {
    s: &'a Spot,
    tier: f64,
    key: usize,
    place: Place,
    in_pos: bool,
    villain: Profile, // The opponent still in with the biggest bet
    adj: Adj,
    equity: f64,
    eff_equity: f64,
}

impl Bot for Bully {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        self.tracker.observe(v);
        if self.tracker.hand != self.last_hand {
            (self.last_hand, self.cbet, self.raises) = (self.tracker.hand, false, 0);
        }

        let s = Spot::new(v, &self.tracker);
        let key = hand_key(&s.cards);
        let place = if s.n_active <= 2 {
            Place::Late
        } else {
            match s.pos {
                Label::Ep => Place::Early,
                Label::Mp => Place::Middle,
                Label::Co | Label::Btn => Place::Late,
                Label::Sb | Label::Bb => Place::Blinds,
            }
        };
        // The first of the biggest bets, as Python's max keeps it
        let villain_seat = (0..v.players.len())
            .filter(|&i| i != s.seat && !v.players[i].folded)
            .fold(None, |best: Option<usize>, i| match best {
                Some(b) if v.players[b].bet >= v.players[i].bet => Some(b),
                _ => Some(i),
            })
            .unwrap_or(s.seat);
        let villain = profile(&self.tracker, villain_seat);
        let adj = exploits(&villain);
        let mut c = Ctx { s: &s, tier: TIERS[key], key, place, in_pos: in_position(v, s.seat), villain, adj, equity: 0.0, eff_equity: 0.0 };

        let decision = if s.street == 0 {
            if s.bb_count < 15.0 { self.short_stack(&c) } else { self.preflop(&c, chance) }
        } else {
            self.postflop(&mut c, chance)
        };

        let (kind, amount) = s.to_action(decision);
        self.raises += (kind == Kind::Raise) as u32;
        if kind == Kind::Check {
            self.checked = Some((self.last_hand, s.street));
        }
        self.tracker.acted(kind, amount, v);
        (kind, amount)
    }
}

impl Bully {
    // Whether we were the last to raise preflop
    fn aggressor(&self) -> bool {
        self.tracker.preflop_raisers.last() == Some(&self.tracker.me)
    }

    fn checked_here(&self, s: &Spot) -> bool {
        self.checked == Some((self.last_hand, s.street))
    }

    // Push or fold, by stack depth
    fn short_stack(&self, c: &Ctx) -> Decision {
        use Decision::*;
        let (s, tier, place) = (c.s, c.tier, c.place);
        let (hu, raises) = (s.n_opp == 1, self.tracker.preflop_raises);
        let raise = || s.raise_to(((2.2 * s.big_blind as f64 + s.bet as f64) as i64) as f64);

        if s.bb_count < 6.0 {
            let shove = tier >= if hu { 0.25 } else { 0.43 } || (!hu && place == Place::Late && tier >= 0.31);
            return if shove { AllIn } else { Fold };
        }

        if s.bb_count < 10.0 {
            if hu {
                if tier >= 0.19 {
                    return AllIn;
                }
            } else if tier >= 0.49 || (place == Place::Late && tier >= 0.37) || (place == Place::Middle && tier >= 0.43) {
                return AllIn;
            }
            return if !s.can_check && s.owed <= s.big_blind && tier >= 0.25 { Call } else { Fold };
        }

        if tier >= 0.76 {
            return AllIn;
        }
        if tier >= 0.55 {
            if raises >= 1 {
                return if tier >= 0.70 { AllIn } else { Fold };
            }
            return raise();
        }
        if place == Place::Late && tier >= 0.43 && raises == 0 {
            return raise();
        }
        if !s.can_check && s.owed <= s.big_blind && tier >= 0.31 { Call } else { Fold }
    }

    fn preflop(&self, c: &Ctx, chance: &mut dyn Chance) -> Decision {
        use Decision::*;
        let (s, tier, place, in_pos, v) = (c.s, c.tier, c.place, c.in_pos, &c.villain);
        let (pot, owed, cur, bb) = (s.pot as f64, s.owed as f64, s.current_bet as f64, s.big_blind as f64);
        let raises = self.tracker.preflop_raises;
        let hu = s.n_opp == 1;

        let mut adj_tier = tier
            + match place {
                Place::Blinds => -0.06,
                Place::Early => -0.04,
                Place::Middle => 0.02,
                Place::Late => 0.10,
            }
            + if hu { 0.18 } else { 0.0 };
        if matches!(place, Place::Late | Place::Middle) {
            adj_tier += c.adj.steal_more;
        }

        if raises >= 3 {
            if tier >= 0.94 {
                return AllIn;
            }
            return if tier >= 0.85 { Call } else { Fold };
        }

        if raises >= 2 {
            if tier >= 0.91 {
                return s.raise_to(((cur * 2.5) as i64) as f64);
            }
            if tier >= 0.82 {
                return if in_pos || tier >= 0.88 || owed < pot * 0.30 { Call } else { Fold };
            }
            if tier >= 0.70 && in_pos && owed < pot * 0.25 {
                return Call;
            }
            return if v.three_bet > 0.10 && v.conf > 0.3 && tier >= 0.64 { Call } else { Fold };
        }

        if s.current_bet > s.big_blind {
            if tier >= 0.88 {
                return s.raise_to(((cur * if in_pos { 3.0 } else { 3.5 }) as i64) as f64);
            }
            if tier >= 0.76 && chance.random() < 0.35 {
                return s.raise_to(((cur * 3.0) as i64) as f64);
            }
            if ["A5s", "A4s", "A3s", "A2s"].map(parse_hand).contains(&c.key) && in_pos && chance.random() < 0.25 {
                return s.raise_to(((cur * 3.0) as i64) as f64);
            }
            if tier >= 0.64 {
                return Call;
            }
            if in_pos && tier >= 0.49 {
                return if owed <= pot * 0.30 || tier >= 0.58 { Call } else { Fold };
            }
            return if place == Place::Blinds && tier >= 0.43 && owed <= pot * 0.30 { Call } else { Fold };
        }

        // Nobody has raised: open, steal or limp
        let steal = || s.raise_to(((2.2 * bb + s.bet as f64) as i64) as f64);
        if adj_tier >= 0.43 {
            let size = if place == Place::Early { 2.5 } else if hu { 2.2 } else { 2.3 };
            return s.raise_to(((size * bb + s.bet as f64) as i64 + self.tracker.limpers as i64 * s.big_blind) as f64);
        }
        if place == Place::Late && adj_tier >= 0.31 && chance.random() < 0.55 {
            return steal();
        }
        if place == Place::Late && adj_tier >= 0.19 && hu {
            return steal();
        }
        if !s.can_check && owed <= bb / 2.0 && tier >= 0.25 { Call } else { Check }
    }

    fn postflop(&mut self, c: &mut Ctx, chance: &mut dyn Chance) -> Decision {
        use Decision::*;
        let s = c.s;
        let mut samples = if s.street == 3 { 2500 } else { 3000 };
        if s.n_opp >= 3 {
            samples = (samples as f64 * 0.8) as usize;
        }
        let eq = chance.random_equity(&s.cards, &s.board, s.n_opp, samples);
        c.equity = eq;
        let (tex, dr) = (texture(&s.board), draws(&s.cards, &s.board));
        let (owed, pot, stack) = (s.owed as f64, s.pot as f64, s.stack as f64);

        let mut eff = eq;
        if s.street != 3 {
            eff += if dr.combo_draw { 0.12 } else if dr.flush_draw { 0.08 } else if dr.oesd { 0.07 } else if dr.gutshot { 0.03 } else { 0.0 };
        }
        if dr.overcards >= 1 && (dr.flush_draw || dr.oesd) {
            eff += 0.04;
        }
        c.eff_equity = eff;

        let a = &c.adj;
        let bonus = Bonus {
            bluff: a.bluff_more - a.bluff_less + a.cbet_light + a.steal_more,
            value: a.value_thin + a.value_wider,
            trap: a.trap_more,
            call: a.call_down - a.respect_raises,
        };

        // Opponents putting chips in have better than random hands, so discount the equity before stacking off
        let mut commit_eq = eq - if s.owed > 0 { 0.10 + if owed > pot * 0.66 { 0.06 } else { 0.0 } } else { 0.0 };
        commit_eq -= 0.05 * (s.n_opp - 1) as f64 + if matches!(s.street, 1 | 2) { 0.04 } else { 0.0 };

        // In a pot raised 3 times or more, only sets, two pair and better, overpairs and made draws keep going
        let raises = self.raises + self.tracker.log.iter().filter(|&&(_, kind, _)| kind == Act::Raise).count() as u32;
        let war_strong = dr.set || dr.two_pair_plus || dr.overpair || dr.made_flush || dr.made_straight;
        if raises >= 3 && s.owed > 0 && !war_strong && eq < 0.90 {
            return if owed <= 0.12 * stack && commit_eq > s.pot_odds + 0.05 { Call } else { Fold };
        }

        if (s.spr < 1.5 || s.bet as f64 > stack * 0.35) && commit_eq >= 0.55 {
            return if s.owed > 0 { AllIn } else { s.pot_bet(0.75) };
        }

        if eq > 0.82 {
            self.monster(c, &tex, &bonus, chance)
        } else if eq > 0.62 {
            self.strong(c, &tex, &dr, &bonus, chance)
        } else if eq > 0.42 {
            self.medium(c, &tex, &bonus, chance)
        } else if (dr.flush_draw || dr.oesd) && s.street != 3 {
            self.draw(c, &dr, &bonus, chance)
        } else {
            self.weak(c, &tex, &bonus, chance)
        }
    }

    fn monster(&self, c: &Ctx, tex: &Tex, bonus: &Bonus, chance: &mut dyn Chance) -> Decision {
        use Decision::*;
        let s = c.s;
        let (hu, river) = (s.n_opp == 1, s.street == 3);

        if s.can_check && !c.in_pos && !self.aggressor() {
            let trap = 0.25 + bonus.trap + if c.villain.agg > 2.0 { 0.15 } else { 0.0 };
            if chance.random() < trap && !river {
                return Check; // To check-raise
            }
        }
        if s.can_check && c.in_pos && !river && tex.dry && chance.random() < 0.20 + bonus.trap {
            return Check;
        }

        if river {
            if s.can_check {
                return if s.spr < 2.0 { AllIn } else { s.pot_bet(if hu { 0.75 } else { 0.80 }) };
            }
            return if s.spr < 2.5 { AllIn } else { s.raise_to(((s.owed as f64 * 2.8) as i64 + s.bet) as f64) };
        }

        if s.spr < 2.0 {
            return if s.can_check { s.pot_bet(0.90) } else { AllIn };
        }
        if s.can_check {
            return s.pot_bet(if tex.wet { 0.75 } else { 0.60 });
        }
        if c.equity > 0.90 && s.spr < 4.0 {
            return AllIn;
        }
        s.raise_to(((s.owed as f64 * 2.5 + s.pot as f64 * 0.3) as i64 + s.bet) as f64)
    }

    fn strong(&mut self, c: &Ctx, tex: &Tex, dr: &Draws, bonus: &Bonus, chance: &mut dyn Chance) -> Decision {
        use Decision::*;
        let s = c.s;
        let (eq, flop) = (c.equity, s.street == 1);
        let made = dr.set || dr.two_pair_plus;

        if s.can_check && self.aggressor() && flop && !self.cbet {
            self.cbet = true;
            return s.pot_bet(if s.n_opp >= 3 { 0.55 } else if tex.dry { 0.33 } else { 0.66 });
        }

        if s.can_check && !c.in_pos && flop && !self.aggressor() && (made || dr.overpair) && chance.random() < 0.35 {
            return Check; // To check-raise
        }

        if s.owed > 0 && self.checked_here(s) && !c.in_pos && made {
            return s.raise_to(((s.owed as f64 * 3.0) as i64 + s.bet) as f64);
        }

        if s.spr < 2.5 && eq > 0.68 {
            return if s.can_check { s.pot_bet(0.75) } else { AllIn };
        }

        if s.can_check {
            if !flop {
                if eq > 0.68 {
                    return s.pot_bet(if s.street == 2 { 0.60 } else { 0.70 });
                }
                if s.street == 2 && !self.cbet && self.aggressor() && eq > 0.55 && chance.random() < 0.50 {
                    return s.pot_bet(0.50); // A delayed c-bet
                }
                if c.in_pos && eq > 0.65 - bonus.value {
                    return s.pot_bet(0.50);
                }
                return Check;
            }
            return s.pot_bet(0.55);
        }

        if c.eff_equity > s.pot_odds + 0.03 {
            if eq > 0.72 && chance.random() < 0.30 {
                return s.raise_to(((s.owed as f64 * 2.5) as i64 + s.bet) as f64);
            }
            return Call;
        }
        if eq > s.pot_odds { Call } else { Fold }
    }

    fn medium(&mut self, c: &Ctx, tex: &Tex, bonus: &Bonus, chance: &mut dyn Chance) -> Decision {
        use Decision::*;
        let s = c.s;
        let (eq, river) = (c.equity, s.street == 3);

        if s.can_check && self.aggressor() && s.street == 1 && !self.cbet {
            let freq = if tex.monotone { 0.30 } else if tex.wet && s.n_opp >= 2 { 0.35 } else if tex.dry { 0.65 } else { 0.55 };
            if chance.random() < freq {
                self.cbet = true;
                return s.pot_bet(if tex.dry { 0.33 } else { 0.50 });
            }
        }

        if s.can_check {
            if c.in_pos {
                if eq > 0.52 && river && chance.random() < 0.30 + bonus.value {
                    return s.pot_bet(0.40);
                }
                if eq > 0.48 && matches!(s.street, 2 | 3) && chance.random() < 0.25 + bonus.bluff {
                    return s.pot_bet(0.33); // A block bet
                }
            } else if river && eq > 0.55 && chance.random() < 0.30 {
                return s.pot_bet(0.45);
            }
            return Check;
        }

        let v = &c.villain;
        if c.eff_equity > s.pot_odds - 0.03 - bonus.call {
            return Call;
        }
        if v.agg > 2.5 && v.conf > 0.3 && eq > s.pot_odds - 0.10 {
            return Call;
        }
        if (s.owed as f64) < s.pot as f64 * 0.35 && eq > 0.32 { Call } else { Fold }
    }

    fn draw(&self, c: &Ctx, dr: &Draws, bonus: &Bonus, chance: &mut dyn Chance) -> Decision {
        use Decision::*;
        let s = c.s;
        let (combo, bluff) = (dr.combo_draw, bonus.bluff);

        if s.can_check {
            let pos = if c.in_pos { 0.10 } else { 0.0 };
            if combo {
                if chance.random() < 0.55 + bluff {
                    return s.pot_bet(0.65);
                }
            } else if dr.flush_draw {
                if chance.random() < 0.40 + bluff + pos {
                    return s.pot_bet(0.55);
                }
            } else if dr.oesd && chance.random() < 0.35 + bluff + pos {
                return s.pot_bet(0.50);
            }
            return Check;
        }

        if combo && self.checked_here(s) && chance.random() < 0.40 {
            return s.raise_to(((s.owed as f64 * 3.0) as i64 + s.bet) as f64);
        }

        let (owed, pot) = (s.owed as f64, s.pot as f64);
        let implied_pot = pot + (s.stack as f64).min(pot * 1.5);
        let implied_odds = owed / (implied_pot + owed);
        if c.eff_equity > implied_odds * if combo { 0.7 } else { 0.85 } {
            return Call;
        }
        if combo {
            return if chance.random() < 0.35 { s.raise_to(((owed * 2.5) as i64 + s.bet) as f64) } else { Call };
        }
        Fold
    }

    fn weak(&mut self, c: &Ctx, tex: &Tex, bonus: &Bonus, chance: &mut dyn Chance) -> Decision {
        use Decision::*;
        let s = c.s;
        let (hu, bluff, v) = (s.n_opp == 1, bonus.bluff, &c.villain);

        if s.can_check && s.street == 3 {
            let mut freq = 0.12 + bluff + if c.in_pos && hu { 0.08 } else { 0.0 };
            freq += if tex.monotone || tex.straight_possible { 0.06 } else { 0.0 };
            freq += if v.fold > 0.50 && v.conf > 0.3 { 0.15 } else { 0.0 };
            if chance.random() < freq {
                return s.pot_bet(0.80);
            }
        }

        if s.can_check && self.aggressor() && s.street == 1 && !self.cbet {
            let freq = if s.n_opp >= 3 { 0.20 } else { 0.50 + bluff + if tex.dry && hu { 0.15 } else { 0.0 } };
            if chance.random() < freq {
                self.cbet = true;
                return s.pot_bet(0.33);
            }
        }

        if s.can_check && s.street == 2 && self.aggressor() && !self.cbet && chance.random() < 0.25 + bluff && hu {
            return s.pot_bet(0.50);
        }

        if s.can_check && c.in_pos && hu && s.street != 3 && chance.random() < 0.15 + bluff + if tex.dry { 0.10 } else { 0.0 } {
            return s.pot_bet(0.35); // A probe
        }

        if s.can_check {
            return Check;
        }

        let (eq, po) = (c.equity, s.pot_odds);
        if v.agg > 2.5 && v.conf > 0.3 && eq > po - 0.08 && chance.random() < 0.30 {
            return Call;
        }
        if eq > po || ((s.owed as f64) < s.pot as f64 * 0.25 && eq > 0.20) {
            return Call;
        }
        if c.in_pos && matches!(s.street, 1 | 2) && hu && chance.random() < 0.12 {
            return Call; // A float
        }
        Fold
    }
}

struct Bonus {
    bluff: f64,
    value: f64,
    trap: f64,
    call: f64,
}

struct Tex {
    wet: bool,
    dry: bool,
    monotone: bool,
    straight_possible: bool,
}

fn texture(board: &[u8]) -> Tex {
    let mut uniq: Vec<i32> = board.iter().map(|&c| value(c)).collect();
    uniq.sort();
    uniq.dedup();
    let top_suit = (0..4).map(|s| board.iter().filter(|&&c| suit(c) == s).count()).max().unwrap();
    let paired = uniq.len() < board.len();
    let connected = uniq.windows(2).any(|w| w[1] - w[0] <= 2);
    let monotone = top_suit >= 3;
    let low_ace: Vec<i32> = uniq.iter().copied().chain(uniq.contains(&14).then_some(1)).collect();
    let wet = (connected && top_suit >= 2 && board.len() <= 4) || monotone || (connected && !paired);
    Tex {
        wet,
        dry: !wet,
        monotone,
        straight_possible: (1..11).any(|lo| low_ace.iter().filter(|&&r| (lo..lo + 5).contains(&r)).count() >= 3),
    }
}

struct Draws {
    flush_draw: bool,
    oesd: bool,
    gutshot: bool,
    combo_draw: bool,
    made_flush: bool,
    made_straight: bool,
    overcards: usize,
    overpair: bool,
    two_pair_plus: bool,
    set: bool,
}

fn draws(cards: &[u8; 2], board: &[u8]) -> Draws {
    let fd = has_flush_draw(cards, board);
    let (oesd, gutshot) = has_straight_draw(cards, board);
    Draws {
        flush_draw: fd,
        oesd,
        gutshot,
        combo_draw: fd && (oesd || gutshot),
        made_flush: has_made_flush(cards, board),
        made_straight: has_made_straight(cards, board),
        overcards: count_overcards(cards, board),
        overpair: has_overpair(cards, board),
        two_pair_plus: has_two_pair_plus(cards, board),
        set: has_set(cards, board),
    }
}
