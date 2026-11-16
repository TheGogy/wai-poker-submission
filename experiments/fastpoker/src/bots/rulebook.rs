// experiments/shallow/rulebook_reads.py: hand tiers and positions preflop, then Monte Carlo equity, hand classes and board
// texture after the flop, with opponent stats changing its frequencies and sizes. Without reads it's rulebook.py, which
// plays as rulebook_reads does against opponents it knows nothing of.

use super::hands::{
    board_scariness, board_texture_class, classify_hand_strength, count_overcards, has_blockers, has_flush_draw, has_nut_flush_draw,
    has_straight_draw, implied_odds_mult, Class, ImpliedOdds, Texture,
};
use super::ranges::{hand_key, is_pair, parse_hand, suit, value, Label};
use super::spot::{Decision, Spot};
use super::tables::{OPEN_SIZE, OPEN_THRESHOLD, POSITION_BONUS, TIER};
use super::tracker::Tracker;
use super::{Bot, Chance, View};
use crate::game::Kind;

// rulebook_params and rulebook_reads_params
const IMPLIED_ODDS: ImpliedOdds = ImpliedOdds {
    nut_flush: 0.18,
    flush: 0.10,
    monotone: -0.12,
    open_ender: 0.12,
    gutshot: 0.05,
    set: 0.15,
    weak_kicker: -0.07,
    overpair_wet: -0.05,
};
const SAMPLES: [[usize; 3]; 2] = [[2500, 3000, 4000], [1800, 2200, 3000]]; // Heads-up (up to 2 opponents) and multiway, by street from the flop
const RESTEAL: f64 = 0.25;
const RESTEAL_VS_FOLDER: f64 = 0.40;
const SQUEEZE: f64 = 0.25;
const ISO_VS_LOOSE: f64 = 0.30;
const SB_LIMP: f64 = 0.25;
const HU_3BET_BLUFF: f64 = 0.18;
const HU_3BET_BLUFF_VS_FOLDER: f64 = 0.30;
const HU_OPEN_TRASH: f64 = 0.50;
const HU_OPEN_TRASH_VS_NIT: f64 = 0.70;
const SLOWPLAY_MONSTER: f64 = 0.25;
const RAISE_VERY_STRONG: f64 = 0.50;
const RAISE_STRONG: f64 = 0.35;
const RAISE_COMBO_DRAW: f64 = 0.35;
const RAISE_AIR_VS_FOLDER: f64 = 0.06;

// By texture: dry, semi-wet, wet
const MEDIUM_CBET: [f64; 3] = [0.70, 0.55, 0.35];
const MARGINAL_CBET: [f64; 3] = [0.55, 0.40, 0.40];
const AIR_CBET: [f64; 3] = [0.42, 0.28, 0.12];

// rulebook_reads_params.PRIORS, MIN_SAMPLE and CONFIDENCE
const PRIORS: Read = Read { vpip: 0.35, pfr: 0.20, aggression: 0.35, fold_to_bet: 0.40, fold_to_3bet: 0.55, conf: 0.0, kind: Type::Unknown };
const CONFIDENCE: [(u32, f64); 6] = [(120, 1.0), (60, 0.85), (30, 0.65), (15, 0.40), (5, 0.20), (0, 0.05)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Type {
    Nit,
    Tag,
    Lag,
    Maniac,
    Fish,
    Unknown,
}

// What we know of an opponent: its stats pulled toward the priors until there are enough of them
#[derive(Clone, Copy, Debug)]
struct Read {
    vpip: f64,
    pfr: f64,
    aggression: f64,
    fold_to_bet: f64,
    fold_to_3bet: f64,
    conf: f64,
    kind: Type,
}

impl Read {
    fn folds_a_lot(&self, threshold: f64, sure: f64) -> bool {
        self.conf > sure && self.fold_to_bet > threshold
    }

    fn folds(&self) -> bool {
        self.folds_a_lot(0.50, 0.3)
    }

    fn calls_a_lot(&self) -> bool {
        self.conf > 0.3 && self.fold_to_bet < 0.30
    }
}

fn read(tracker: &Tracker, seat: Option<usize>) -> Read {
    let Some(seat) = seat else { return PRIORS };
    let st = tracker.stats(seat);
    let blend = |hits: u32, n: u32, need: f64, prior: f64| {
        let raw = if n > 0 { hits as f64 / n as f64 } else { prior };
        let weight = (n as f64 / need).min(1.0);
        raw * weight + prior * (1.0 - weight)
    };
    let mut v = Read {
        vpip: blend(st.vpip, st.vpip_opp, 8.0, PRIORS.vpip),
        pfr: blend(st.pfr, st.vpip_opp, 8.0, PRIORS.pfr),
        aggression: blend(st.aggression, st.aggression_opp, 8.0, PRIORS.aggression),
        fold_to_bet: blend(st.fold_to_bet, st.fold_to_bet_opp, 6.0, PRIORS.fold_to_bet),
        fold_to_3bet: blend(st.fold_to_3bet, st.fold_to_3bet_opp, 5.0, PRIORS.fold_to_3bet),
        conf: CONFIDENCE.iter().find(|&&(least, _)| st.actions() >= least).unwrap().1,
        kind: Type::Unknown,
    };
    v.kind = classify(&v);
    v
}

fn classify(v: &Read) -> Type {
    use Type::*;
    if v.conf < 0.25 {
        Unknown
    } else if v.vpip < 0.18 && v.pfr < 0.12 {
        Nit
    } else if v.vpip < 0.28 && v.aggression > 0.40 {
        Tag
    } else if v.vpip > 0.45 && v.aggression > 0.50 {
        Maniac
    } else if v.vpip > 0.40 && v.aggression > 0.35 {
        Lag
    } else if v.vpip > 0.40 && v.aggression < 0.30 {
        Fish
    } else if v.vpip < 0.30 {
        Tag
    } else {
        Unknown
    }
}

// Its state between turns, apart from the tracker, so hybrid can share a tracker with ranger
#[derive(Default)]
pub struct Rules {
    reads: bool,
    last_hand: u32,
    aggressor: bool, // Whether we raised preflop this hand
}

pub struct Rulebook {
    tracker: Tracker,
    rules: Rules,
}

impl Rulebook {
    pub fn new(reads: bool) -> Rulebook {
        Rulebook { tracker: Tracker::default(), rules: Rules::reads(reads) }
    }
}

impl Bot for Rulebook {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        self.tracker.observe(v);
        let s = Spot::new(v, &self.tracker);
        let (kind, amount) = s.to_action(self.rules.decide(&s, &self.tracker, chance));
        self.tracker.acted(kind, amount, v);
        (kind, amount)
    }
}

// The spot, with the reads and what the postflop sets
struct Ctx<'a> {
    s: &'a Spot,
    tracker: &'a Tracker,
    villain: Read, // The first opponent still in
    raiser: Read,  // The last opponent to raise preflop
    equity: f64,
    eff_equity: f64,
    texture: Texture,
    overcards: usize,
    aggressor: bool,
}

impl Rules {
    pub fn reads(reads: bool) -> Rules {
        Rules { reads, ..Rules::default() }
    }

    pub fn decide(&mut self, s: &Spot, tracker: &Tracker, chance: &mut dyn Chance) -> Decision {
        let (villain, raiser) = if self.reads { (read(tracker, s.villain_seat), read(tracker, s.raiser_seat)) } else { (PRIORS, PRIORS) };

        if tracker.hand != self.last_hand {
            self.last_hand = tracker.hand;
            self.aggressor = false;
        }

        let mut c = Ctx { s, tracker, villain, raiser, equity: 0.0, eff_equity: 0.0, texture: Texture::Dry, overcards: 0, aggressor: self.aggressor };

        if s.street == 0 {
            let key = hand_key(&s.cards);
            let decision = preflop(&c, chance, key, TIER[key]);
            self.aggressor = self.aggressor || matches!(decision, Decision::AllIn | Decision::Raise(_));
            decision
        } else {
            postflop(&mut c, chance)
        }
    }
}

fn preflop(c: &Ctx, chance: &mut dyn Chance, key: usize, tier: f64) -> Decision {
    use Decision::*;
    use Label::*;
    let s = c.s;
    let adj_tier = tier + POSITION_BONUS[s.pos as usize];
    let raises = c.tracker.preflop_raises;
    let facing_raise = s.current_bet > s.big_blind;
    let (owed, pot, stack, bb, cur) = (s.owed as f64, s.pot as f64, s.stack as f64, s.big_blind as f64, s.current_bet as f64);
    let pair_up_to = |rank: i32| is_pair(key) && value(s.cards[0]) <= rank;

    if s.n_active <= 2 {
        return heads_up(c, chance, tier, raises, facing_raise);
    }

    if s.bb_count < 12.0 {
        return short_stack(s, tier, adj_tier, facing_raise);
    }

    if raises >= 4 {
        if tier >= 0.97 {
            return AllIn;
        }
        return if tier >= 0.94 && owed < stack * 0.5 { Call } else { Fold };
    }

    if raises >= 3 && cur > bb * 7.0 {
        if tier >= 0.94 {
            return AllIn;
        }
        return if tier >= 0.90 || (tier >= 0.80 && owed < stack * 0.20) { Call } else { Fold };
    }

    if raises >= 2 && cur > bb * 2.5 {
        if tier >= 0.94 {
            return s.raise_to(cur * 2.5);
        }
        if tier >= 0.85 {
            return if matches!(c.raiser.kind, Type::Lag | Type::Maniac) { s.raise_to(cur * 2.3) } else { Call };
        }
        if tier >= 0.72 || (tier >= 0.64 && matches!(s.pos, Btn | Co) && owed < pot * 0.30) {
            return Call;
        }
        return if pair_up_to(9) && s.effective_stack as f64 > owed * 10.0 { Call } else { Fold };
    }

    if facing_raise {
        let r = c.raiser;

        if tier >= 0.85 {
            return s.raise_to(cur * if s.n_active > 3 { 3.5 } else { 3.0 });
        }

        if tier >= 0.54 && matches!(s.pos, Btn | Co) {
            let freq = if r.conf > 0.3 && r.fold_to_3bet > 0.55 { RESTEAL_VS_FOLDER * r.conf } else { RESTEAL };

            if ["A5s", "A4s", "A3s", "A2s", "KQo", "AJo"].map(parse_hand).contains(&key) && chance.random() < freq {
                return s.raise_to(cur * 3.0);
            }
        }

        if tier >= 0.72 && matches!(s.pos, Sb | Bb) && s.n_active > 3 && chance.random() < SQUEEZE {
            return s.raise_to(cur * 3.5);
        }

        if tier >= 0.54 && r.conf > 0.35 && r.vpip > 0.45 && matches!(s.pos, Btn | Co | Sb) && chance.random() < ISO_VS_LOOSE * r.conf {
            return s.raise_to(cur * 3.0);
        }

        if tier >= 0.64 || (tier >= 0.54 && matches!(s.pos, Btn | Co | Bb)) {
            return Call;
        }
        if pair_up_to(7) && s.effective_stack as f64 > owed * 12.0 {
            return Call;
        }
        if tier >= 0.42 && matches!(s.pos, Btn | Co) && suit(s.cards[0]) == suit(s.cards[1]) && owed < pot * 0.30 {
            return Call;
        }
        if s.pos == Bb && ((tier >= 0.42 && s.pot_odds < 0.30) || (tier >= 0.30 && s.pot_odds < 0.20)) {
            return Call;
        }
        return Fold;
    }

    if s.pos == Bb && s.can_check {
        if tier >= 0.80 {
            return s.raise_to(pot + bb * 2.5);
        }
        if c.tracker.limpers > 0 && tier >= 0.64 {
            return s.raise_to((s.big_blind * (3 + c.tracker.limpers as i64)) as f64);
        }
        return Check;
    }

    if adj_tier >= OPEN_THRESHOLD[s.pos as usize] {
        return s.raise_to(bb * OPEN_SIZE[s.pos as usize]);
    }

    if s.pos == Sb && tier >= 0.30 && s.can_check && chance.random() < SB_LIMP {
        return Call;
    }

    Fold
}

fn heads_up(c: &Ctx, chance: &mut dyn Chance, tier: f64, raises: u32, facing_raise: bool) -> Decision {
    use Decision::*;
    use Label::*;
    let (s, v) = (c.s, c.villain);
    let (owed, pot, stack, bb, cur) = (s.owed as f64, s.pot as f64, s.stack as f64, s.big_blind as f64, s.current_bet as f64);

    if s.bb_count < 10.0 {
        if tier >= 0.30 || (tier >= 0.18 && s.pos != Bb) {
            return AllIn;
        }
        if s.pos == Bb && tier >= 0.18 && owed <= stack * 0.5 {
            return Call;
        }
        if s.can_check {
            return Check;
        }
        return if s.owed <= s.big_blind && tier >= 0.18 { Call } else { Fold };
    }

    if raises >= 3 {
        if tier >= 0.94 {
            return AllIn;
        }
        return if tier >= 0.85 { Call } else { Fold };
    }

    if raises >= 2 {
        if tier >= 0.90 {
            return s.raise_to(cur * 2.5);
        }
        return if tier >= 0.64 || (tier >= 0.42 && owed < pot * 0.30) { Call } else { Fold };
    }

    if facing_raise {
        if tier >= 0.80 {
            return s.raise_to((s.current_bet * 3) as f64);
        }
        let freq = if v.folds() { HU_3BET_BLUFF_VS_FOLDER * v.conf } else { HU_3BET_BLUFF };
        if tier >= 0.42 && chance.random() < freq {
            return s.raise_to((s.current_bet * 3) as f64);
        }
        return if tier >= 0.30 || (tier >= 0.18 && owed < pot * 0.35) { Call } else { Fold };
    }

    if tier >= 0.18 {
        return s.raise_to(bb * 2.5);
    }

    if matches!(s.pos, Btn | Sb) {
        let freq = if v.conf > 0.3 && v.kind == Type::Nit { HU_OPEN_TRASH_VS_NIT } else { HU_OPEN_TRASH };
        if chance.random() < freq {
            return s.raise_to(((bb * 2.2) as i64) as f64);
        }
    }

    if s.can_check {
        return Check;
    }
    if s.owed <= s.big_blind { Call } else { Fold }
}

fn short_stack(s: &Spot, tier: f64, adj_tier: f64, facing_raise: bool) -> Decision {
    use Decision::*;
    let (owed, stack) = (s.owed as f64, s.stack as f64);

    if s.bb_count < 5.0 {
        return if tier >= 0.42 || (tier >= 0.30 && s.n_active <= 3) { AllIn } else { Fold };
    }

    if s.bb_count < 8.0 {
        if facing_raise {
            return if tier >= 0.64 || (tier >= 0.54 && owed < stack * 0.4) { AllIn } else { Fold };
        }
        return if adj_tier >= 0.42 { AllIn } else { Fold };
    }

    if facing_raise {
        if tier >= 0.64 {
            return AllIn;
        }
        return if tier >= 0.54 && owed < stack * 0.35 { Call } else { Fold };
    }

    if adj_tier >= if s.n_active > 3 { 0.54 } else { 0.42 } {
        return AllIn;
    }
    if tier >= 0.80 {
        return s.raise_to(s.big_blind as f64 * 2.5);
    }
    Fold
}

fn postflop(c: &mut Ctx, chance: &mut dyn Chance) -> Decision {
    use Class::*;
    use Decision::*;
    let s = c.s;
    let samples = SAMPLES[(s.n_opp > 2) as usize][s.street - 1];
    c.equity = chance.random_equity(&s.cards, &s.board, s.n_opp, samples);
    c.eff_equity = (c.equity * implied_odds_mult(&s.cards, &s.board, s.street == 3, s.stack, s.pot, &IMPLIED_ODDS)).min(0.99);
    c.texture = board_texture_class(&s.board);
    c.overcards = count_overcards(&s.cards, &s.board);
    let class = classify_hand_strength(&s.cards, &s.board, c.equity);

    if s.can_check && should_check_raise(c, chance, class) {
        return Check;
    }

    if s.spr < 1.5 && c.equity > 0.45 && (s.owed > 0 || c.equity > 0.55) {
        return AllIn;
    }

    match class {
        Monster | VeryStrong | Strong => play_made(c, chance, class),
        Medium => play_medium(c, chance),
        Drawing | WeakDraw if s.street != 3 => play_draw(c, chance),
        Marginal => play_marginal(c, chance),
        _ => play_air(c, chance),
    }
}

fn should_check_raise(c: &Ctx, chance: &mut dyn Chance, class: Class) -> bool {
    let (s, v) = (c.s, c.villain);

    if s.n_opp != 1 || matches!(s.pos, Label::Btn | Label::Co) {
        return false;
    }
    if class == Class::Monster && s.street == 1 {
        return chance.random() < 0.35;
    }
    if class == Class::VeryStrong && v.conf > 0.3 && v.aggression > 0.45 && matches!(s.street, 1 | 2) {
        return chance.random() < if s.street == 1 { 0.30 } else { 0.20 };
    }
    if class == Class::Drawing && v.conf > 0.3 && v.aggression > 0.50 && s.street == 1 {
        return chance.random() < 0.15;
    }
    false
}

fn value_size(c: &Ctx) -> f64 {
    let s = c.s;
    let mut base: f64 = match s.street {
        1 => [0.33, 0.50, 0.65][c.texture as usize],
        2 => 0.60,
        _ => 0.70,
    };

    if c.equity > 0.85 {
        base += 0.10;
    } else if c.equity > 0.75 {
        base += 0.05;
    } else if c.equity < 0.55 {
        base -= 0.10;
    }

    base += match c.villain.kind {
        Type::Fish => 0.12,
        Type::Maniac => 0.05,
        Type::Nit => -0.10,
        _ => 0.0,
    };

    if s.spr < 3.0 && c.equity > 0.65 {
        base = base.max(0.75);
    }

    0.25f64.max(base.min(1.2))
}

fn bluff_size(c: &Ctx) -> f64 {
    match c.s.street {
        1 => if c.texture == Texture::Dry { 0.33 } else { 0.50 },
        2 => 0.55,
        _ => if c.villain.fold_to_bet > 0.55 { 0.65 } else { 0.80 },
    }
}

// Monsters, very strong and strong hands: get the stacks in when they're short, raise some bets, and bet for value
fn play_made(c: &Ctx, chance: &mut dyn Chance, class: Class) -> Decision {
    use Decision::*;
    let s = c.s;
    let (owed, bet) = (s.owed as f64, s.bet);
    let (spr_all_in, short_size): (f64, f64) = match class {
        Class::Monster => (2.5, 0.80),
        Class::VeryStrong => (2.0, 0.75),
        _ => (2.5, 0.75),
    };

    if s.spr < spr_all_in && (class != Class::Strong || c.equity > 0.65) {
        return if s.owed > 0 { AllIn } else { s.pot_bet(short_size) };
    }

    match class {
        Class::Monster => {
            if s.can_check && s.street == 1 && matches!(s.pos, Label::Btn | Label::Co) && s.n_opp == 1 && chance.random() < SLOWPLAY_MONSTER {
                return Check;
            }
            if s.owed > 0 {
                return if s.spr < 5.0 { AllIn } else { s.raise_to(((owed * 3.0) as i64 + bet) as f64) };
            }
        }
        Class::VeryStrong => {
            if s.owed > 0 {
                if c.equity > s.pot_odds + 0.10 && chance.random() < RAISE_VERY_STRONG {
                    return s.raise_to(((owed * 2.5) as i64 + bet) as f64);
                }
                return Call;
            }
        }
        _ if s.owed > 0 => {
            if c.eff_equity > s.pot_odds + 0.05 {
                if c.equity > 0.70 && chance.random() < RAISE_STRONG {
                    return s.raise_to(((owed * 2.5) as i64 + bet) as f64);
                }
                return Call;
            }
            let v = c.villain;
            return if c.eff_equity > s.pot_odds || (v.conf > 0.3 && v.aggression > 0.50 && c.equity > s.pot_odds - 0.05) { Call } else { Fold };
        }
        _ => {}
    }

    s.pot_bet(value_size(c))
}

fn play_medium(c: &Ctx, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    let (s, v) = (c.s, c.villain);

    if s.owed > 0 {
        return if c.eff_equity > s.pot_odds || (v.conf > 0.35 && v.aggression > 0.55 && c.equity > s.pot_odds - 0.06) { Call } else { Fold };
    }

    if c.aggressor && s.street == 1 {
        let mut freq = MEDIUM_CBET[c.texture as usize] * if s.n_opp >= 3 { 0.4 } else { 1.0 };
        if v.folds() {
            freq += 0.15 * v.conf;
        }
        if c.equity > 0.48 || (c.overcards >= 1 && chance.random() < freq) {
            return s.pot_bet(if c.texture == Texture::Dry { 0.33 } else { 0.50 });
        }
        return Check;
    }

    if s.street == 2 {
        if c.aggressor && c.equity > 0.53 {
            let freq = if v.folds() { 0.65 * v.conf + 0.35 } else { 0.50 };
            if chance.random() < freq {
                return s.pot_bet(0.55);
            }
        }
        if matches!(s.pos, Label::Btn | Label::Co) && c.equity > 0.50 && s.n_opp == 1 && chance.random() < 0.30 {
            return s.pot_bet(0.45);
        }
        return Check;
    }

    if s.street == 3 && c.equity > 0.58 && s.n_opp == 1 {
        if v.kind == Type::Fish && v.conf > 0.3 {
            return s.pot_bet(0.55);
        }
        if chance.random() < 0.30 {
            return s.pot_bet(0.45);
        }
    }

    Check
}

fn play_draw(c: &Ctx, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    let (s, v) = (c.s, c.villain);
    let fd = has_flush_draw(&s.cards, &s.board);
    let (oesd, gutshot) = has_straight_draw(&s.cards, &s.board);
    let combo = fd && (oesd || gutshot);
    // freq, freq in position, size, call up to, and the bonus against a folder: rulebook_reads_params.DRAWS
    let (freq, freq_in_position, size, call_up_to, vs_folder) = if combo {
        (0.55, 0.55, 0.60, 0.50, 0.10)
    } else if fd && has_nut_flush_draw(&s.cards, &s.board) {
        (0.40, 0.50, 0.55, 0.42, 0.15)
    } else if fd {
        (0.30, 0.40, 0.50, 0.38, 0.12)
    } else if oesd {
        (0.30, 0.30, 0.50, 0.33, 0.12)
    } else {
        (0.18, 0.18, 0.45, 0.18, 0.0)
    };
    let gutshot_only = !fd && !oesd;

    if s.can_check {
        let mut freq = if matches!(s.pos, Label::Btn | Label::Co) { freq_in_position } else { freq };
        if v.folds() {
            freq += vs_folder * v.conf;
        }
        if gutshot_only && s.n_opp != 1 {
            return Check;
        }
        return if chance.random() < freq { s.pot_bet(size) } else { Check };
    }

    if combo && c.eff_equity > s.pot_odds {
        if chance.random() < RAISE_COMBO_DRAW && s.spr > 3.0 {
            return s.raise_to(((s.owed as f64 * 2.5) as i64 + s.bet) as f64);
        }
        return Call;
    }

    if c.eff_equity > s.pot_odds || (s.owed as f64) < s.pot as f64 * call_up_to { Call } else { Fold }
}

fn play_marginal(c: &Ctx, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    let (s, v) = (c.s, c.villain);

    if s.owed > 0 {
        if c.eff_equity > s.pot_odds {
            return Call;
        }
        if v.conf > 0.35 && v.aggression > 0.55 && c.equity > s.pot_odds - 0.08 && chance.random() < 0.40 * v.conf {
            return Call;
        }
        return Fold;
    }

    if c.aggressor && s.street == 1 && s.n_opp <= 2 {
        let mut freq = MARGINAL_CBET[c.texture as usize];
        if v.folds() {
            freq += 0.15 * v.conf;
        }
        if c.overcards >= 1 && chance.random() < freq {
            return s.pot_bet(if c.texture == Texture::Dry { 0.33 } else { 0.45 });
        }
    }

    if matches!(s.pos, Label::Btn | Label::Co) && s.n_opp == 1 && s.street == 2 && chance.random() < 0.20 {
        return s.pot_bet(0.40);
    }

    Check
}

fn play_air(c: &Ctx, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    let (s, v) = (c.s, c.villain);

    if s.owed > 0 {
        if c.equity > s.pot_odds && (s.owed as f64) < s.pot as f64 * 0.12 {
            return Call;
        }
        if s.n_opp == 1 && s.spr > 4.0 && s.street != 3 && v.folds_a_lot(0.55, 0.35) && chance.random() < RAISE_AIR_VS_FOLDER * v.conf {
            return s.raise_to(((s.owed as f64 * 2.8) as i64 + s.bet) as f64);
        }
        return Fold;
    }

    let bluff = |chance: &mut dyn Chance, freq: f64| if chance.random() < freq { s.pot_bet(bluff_size(c)) } else { Check };

    if c.aggressor && s.street == 1 {
        let mut freq = AIR_CBET[c.texture as usize] * if s.n_opp >= 3 { 0.25 } else { 1.0 };
        if c.overcards >= 1 {
            freq += 0.08;
        }
        if v.folds() {
            freq += 0.15 * v.conf;
        } else if v.calls_a_lot() {
            freq *= 0.3;
        }
        return bluff(chance, freq);
    }

    if c.aggressor && s.street == 2 && s.n_opp == 1 {
        let mut freq = if v.folds() { 0.28 * v.conf } else if v.calls_a_lot() { 0.05 } else { 0.15 };
        if value(s.board[3]) >= 12 {
            freq += 0.10;
        }
        return bluff(chance, freq);
    }

    if s.street == 3 && s.n_opp == 1 {
        let mut freq = if v.folds_a_lot(0.55, 0.35) { 0.20 * v.conf } else if v.calls_a_lot() { 0.02 } else { 0.08 };
        if has_blockers(&s.cards, &s.board) {
            freq += 0.06;
        }
        if board_scariness(&s.board) > 0.6 {
            freq *= 0.5;
        }
        return bluff(chance, freq);
    }

    if matches!(s.pos, Label::Btn | Label::Co) && s.n_opp == 1 && s.street == 2 {
        let freq = if v.folds() { 0.18 * v.conf } else { 0.10 };
        if chance.random() < freq {
            return s.pot_bet(0.40);
        }
    }

    Check
}
