// experiments/shallow/bayes_reader.py: a naive-Bayes read of each opponent's archetype sets the hands we put it on and
// how often we expect it to fold, and fixed rules decide on top of those numbers. With common/pushfold.py's shove_gain.

use super::ranges::{board_texture, draw_class, hand_key, hand_rank, has_ace_blocker, is_pair, position, postflop_commit_eq, preflop_commit_threshold, suit, Label};
use super::spot::{Decision, Spot};
use super::tables::*;
use super::tracker::{Act, Tracker, POST_BET, PRE, PRE_RAISED, SHOVE};
use super::{Bot, Chance, View};
use crate::game::Kind;

const N: usize = ARCHETYPES.len();
type Hist = [f64; 20];

#[derive(Default)]
pub struct BayesReader {
    tracker: Tracker,
}

struct Opp {
    bet: i64,
    total: i64,
    call: f64,
    hist: Hist,
}

struct Context {
    pos: f64,
    n_opp: usize,
    combined_fold: f64,
    station: f64,
    hists: Vec<Hist>,
    aggs: Vec<f64>,
    maniac: f64,
    max_bet: i64,
    eff_bb: f64,
    shove_opps: Vec<Opp>,
}

impl BayesReader {
    // How likely each archetype is
    fn archetypes(&self, seat: usize) -> [f64; N] {
        let st = self.tracker.stats(seat);
        let mut logp = [0.0; N];

        for (a, lp) in logp.iter_mut().enumerate() {
            // Its actions so far, by their counts, in the order Python's dict has them
            let sum: f64 = st.order.iter().map(|&(c, k)| st.get(c, k) as f64 * likelihood(a, c, k, 1e-3).ln()).sum();
            *lp = PRIOR[a].ln() + TEMPER * sum;
        }

        let top = logp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w = logp.map(|x| (x - top).exp());
        let total: f64 = w.iter().sum();
        w.map(|x| x / total)
    }

    // Its folds facing a bet in context, starting from its archetypes' and moving to its own as they come in
    fn fold_rate(&self, seat: usize, mix: &[f64; N], context: usize) -> f64 {
        let st = self.tracker.stats(seat);
        let prior: f64 = (0..N).map(|a| mix[a] * likelihood(a, context, 0, 0.0)).sum();
        let folds = st.get(context, 0) as f64;
        let seen: u32 = [0, 2, 3, SHOVE].iter().map(|&k| st.get(context, k)).sum();
        (folds + PRIOR_WEIGHT * prior) / (seen as f64 + PRIOR_WEIGHT)
    }

    fn aggression(&self, seat: usize) -> f64 {
        let kinds = self.tracker.stats(seat).kinds;
        let denom = kinds[Act::Call as usize] + kinds[Act::Check as usize] + kinds[Act::Raise as usize];
        if denom >= 4 { kinds[Act::Raise as usize] as f64 / denom as f64 } else { 0.5 }
    }

    // Its hands, by twentieths from the strongest, behind what it has done this hand
    fn hand_range(&self, seat: usize, mix: &[f64; N]) -> Hist {
        let (mut raised, mut reraised, mut called, mut shoved) = (false, false, false, false);

        for &(who, kind, all_in) in &self.tracker.log {
            if who == seat && kind == Act::Raise {
                reraised = reraised || raised || all_in;
                raised = true;
                shoved = shoved || all_in;
            } else if who == seat && kind == Act::Call {
                called = true;
            }
        }

        let key = if reraised { 3 } else if raised { 2 } else if called { 1 } else { 0 };
        let arch: Hist = std::array::from_fn(|b| (0..N).map(|a| mix[a] * RANGES[a][key][b]).sum());
        let st = self.tracker.stats(seat);
        let seen = st.vpip_opp as f64;

        if !(shoved && seen > 0.0) || !self.tracker.board.is_empty() {
            return arch;
        }

        // Its shove can't come only from its archetype's hands when it shoves more often, so move toward the strongest
        // share of hands it shoves, as we see more of it
        let f = 0.05f64.max(1.0f64.min((st.get(PRE, SHOVE) + st.get(PRE_RAISED, SHOVE)) as f64 / seen));
        let w = seen / (seen + PRIOR_WEIGHT);
        std::array::from_fn(|b| {
            let top = 1.0f64.min(0.0f64.max(f * 20.0 - b as f64)) / (f * 20.0);
            (1.0 - w) * arch[b] + w * top
        })
    }

    fn shove_opp(&self, v: &View, seat: usize, mix: &[f64; N]) -> Opp {
        let p = &v.players[seat];
        let call = if p.stack == 0 { 1.0 } else { 1.0 - self.fold_rate(seat, mix, PRE_RAISED) };
        let acted = self.tracker.log.iter().any(|&(who, kind, _)| who == seat && matches!(kind, Act::Call | Act::Raise));
        Opp { bet: p.bet, total: p.bet + p.stack, call, hist: if acted { self.hand_range(seat, mix) } else { [1.0; 20] } }
    }

    fn context(&self, v: &View, s: &Spot) -> Context {
        let contesting: Vec<usize> = (0..v.players.len()).filter(|&i| !v.players[i].folded && i != s.seat).collect();
        let mixes: Vec<[f64; N]> = contesting.iter().map(|&seat| self.archetypes(seat)).collect();
        let folds: Vec<f64> = contesting.iter().zip(&mixes).map(|(&seat, mix)| self.fold_rate(seat, mix, if s.board.is_empty() { PRE_RAISED } else { POST_BET })).collect();
        let maniac = s.raiser_seat.map_or(0.0, |seat| self.archetypes(seat)[MANIAC]);

        Context {
            pos: position(&v.players, s.seat),
            n_opp: contesting.len().max(1),
            combined_fold: folds.iter().product(), // A bluff only works if everyone folds
            station: folds.iter().map(|f| 1.0 - f).fold(0.45, f64::max),
            hists: contesting.iter().zip(&mixes).map(|(&seat, mix)| self.hand_range(seat, mix)).collect(),
            aggs: contesting.iter().map(|&seat| self.aggression(seat)).collect(),
            maniac,
            max_bet: s.stack + s.bet,
            eff_bb: s.stack as f64 / s.big_blind as f64,
            shove_opps: contesting.iter().zip(&mixes).map(|(&seat, mix)| self.shove_opp(v, seat, mix)).collect(),
        }
    }
}

fn likelihood(archetype: usize, context: usize, kind: usize, missing: f64) -> f64 {
    let p = LIKELIHOOD[archetype][context][kind];
    if p.is_nan() { missing } else { p }
}

fn equity(s: &Spot, ctx: &Context, chance: &mut dyn Chance) -> f64 {
    chance.equity(&s.cards, &s.board, &vec![0.0; ctx.hists.len()], &ctx.aggs, MC_SIMS, Some(&ctx.hists))
}

// pushfold.calling_equity: our equity against the strongest call share of hist
fn calling_equity(key: usize, hist: &Hist, call: f64) -> f64 {
    let row = &EQUITY[key];
    let mut left = call * hist.iter().sum::<f64>();
    let (mut eq, mut w) = (0.0, 0.0);

    for (b, &mass) in hist.iter().enumerate() {
        let take = mass.min(left);
        eq += take * row[b];
        w += take;
        left -= take;

        if left <= 0.0 {
            break;
        }
    }

    if w != 0.0 { eq / w } else { 0.5 }
}

// pushfold.shove_gain: chips a shove wins on average over folding
fn shove_gain(cards: &[u8; 2], pot: i64, bet: i64, total: i64, opps: &[Opp]) -> f64 {
    let key = hand_key(cards);
    let (mut gain, mut none_yet) = (0.0, 1.0);
    let mut order: Vec<&Opp> = opps.iter().collect();
    order.sort_by_key(|o| o.call < 1.0); // Those already all in are in for sure, so they're the first callers

    for o in order {
        let call = o.call.clamp(0.0, 1.0);

        if call <= 0.0 {
            continue;
        }

        let risk = total.min(o.total);
        let fin = (pot - bet - o.bet + 2 * risk) as f64;
        let eq = calling_equity(key, &o.hist, call);
        gain += none_yet * call * (eq * fin - (risk - bet) as f64);
        none_yet *= 1.0 - call;
    }

    gain + none_yet * pot as f64
}

fn preflop(s: &Spot, ctx: &Context, tracker: &Tracker, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    let hr = hand_rank(&s.cards);
    let (bb, pos, pot, owed) = (s.big_blind, ctx.pos, s.pot, s.owed);
    let cur = if s.current_bet != 0 { s.current_bet } else { s.big_blind };
    let (max_bet, eff_bb) = (ctx.max_bet, ctx.eff_bb);
    let raised = cur > bb + 1;

    // Short stack: all in or nothing, whichever wins more chips against our reads
    if eff_bb <= 12.0 && !s.can_check {
        return if shove_gain(&s.cards, pot, s.bet, max_bet, &ctx.shove_opps) > 0.0 { AllIn } else { Fold };
    }

    let commit_bb = owed.min(max_bet) as f64 / bb as f64;

    if eff_bb > 12.0 && !(owed as f64 >= 0.22 * max_bet as f64 || commit_bb >= 25.0) {
        return chart(s, ctx, tracker, chance);
    }

    if !raised {
        if hr >= OPEN_BASE - 0.13 * pos {
            return s.raise_to(((bb as f64 * 2.2 + (bb * tracker.limpers as i64) as f64) as i64) as f64);
        }

        return Check;
    }

    if hr >= THREEBET_VALUE {
        let agg = s.raise_to(((cur as f64 * 2.3) as i64) as f64);

        if !(agg == AllIn && hr < preflop_commit_threshold(eff_bb)) {
            return agg;
        }
    }

    if hr < 0.48 {
        return Fold;
    }

    let margin = 0.015 + 0.03 * ctx.n_opp.saturating_sub(1) as f64 + 0.02 * ((commit_bb - 25.0) / 75.0).max(0.0);
    if equity(s, ctx, chance) >= owed as f64 / (pot + owed) as f64 + margin { Call } else { Fold }
}

fn chart(s: &Spot, ctx: &Context, tracker: &Tracker, chance: &mut dyn Chance) -> Decision {
    use Decision::*;
    use Label::*;
    let key = hand_key(&s.cards);
    let tier = TIER[key];
    let raises = tracker.preflop_raises;
    let facing_raise = s.current_bet > s.big_blind;
    let small_pair = is_pair(key) && tier < 0.80;
    let (owed, pot, stack, bb) = (s.owed as f64, s.pot as f64, s.stack as f64, s.big_blind as f64);

    if s.n_active <= 2 {
        return chart_heads_up(s, ctx, chance, tier, raises, facing_raise);
    }

    // Facing a 5-bet or more: only the very best hands are still good
    if raises >= 4 {
        if tier >= 0.97 {
            return AllIn;
        }
        return if tier >= 0.94 && owed < stack * 0.5 { Call } else { Fold };
    }

    // Facing a big 4-bet
    if raises >= 3 && s.current_bet > s.big_blind * 7 {
        if tier >= 0.94 {
            return AllIn;
        }
        return if tier >= 0.90 || (tier >= 0.80 && owed < stack * 0.20) { Call } else { Fold };
    }

    // Facing a 3-bet
    if raises >= 2 && s.current_bet as f64 > bb * 2.5 {
        if tier >= 0.94 || (tier >= 0.85 && ctx.maniac > 0.5) {
            return s.raise_to(s.current_bet as f64 * 2.5);
        }
        if tier >= 0.72 || (tier >= 0.64 && matches!(s.pos, Btn | Co) && owed < pot * 0.30) {
            return Call;
        }
        return if small_pair && s.effective_stack as f64 > owed * 10.0 { Call } else { Fold };
    }

    // Facing an open raise
    if facing_raise {
        if tier >= 0.85 {
            return s.raise_to(s.current_bet as f64 * if s.n_active > 3 { 3.5 } else { 3.0 });
        }
        if tier >= 0.64 || (tier >= 0.54 && matches!(s.pos, Btn | Co | Bb)) {
            return Call;
        }
        if small_pair && s.effective_stack as f64 > owed * 12.0 {
            return Call;
        }
        let suited = suit(s.cards[0]) == suit(s.cards[1]);
        if tier >= 0.42 && matches!(s.pos, Btn | Co) && suited && owed < pot * 0.30 {
            return Call;
        }
        if s.pos == Bb && ((tier >= 0.42 && s.pot_odds < 0.30) || (tier >= 0.30 && s.pot_odds < 0.20)) {
            return Call;
        }
        return Fold;
    }

    // Everyone limped or folded to us in the big blind
    if s.pos == Bb && s.can_check {
        if tier >= 0.80 {
            return s.raise_to(pot + bb * 2.5);
        }
        if tracker.limpers > 0 && tier >= 0.64 {
            return s.raise_to(bb * (3 + tracker.limpers) as f64);
        }
        return Check;
    }

    // Nobody has raised: open, with more hands the later our position
    let label = s.pos as usize;
    if tier + POSITION_BONUS[label] >= OPEN_THRESHOLD[label] {
        return s.raise_to(bb * OPEN_SIZE[label]);
    }

    Fold
}

fn chart_heads_up(s: &Spot, ctx: &Context, chance: &mut dyn Chance, tier: f64, raises: u32, facing_raise: bool) -> Decision {
    use Decision::*;
    let (owed, pot, bb) = (s.owed as f64, s.pot as f64, s.big_blind as f64);

    if raises >= 3 {
        if tier >= 0.94 {
            return AllIn;
        }
        return if tier >= 0.85 { Call } else { Fold };
    }

    if raises >= 2 {
        if tier >= 0.90 {
            return s.raise_to(s.current_bet as f64 * 2.5);
        }
        return if tier >= 0.64 || (tier >= 0.42 && owed < pot * 0.30) { Call } else { Fold };
    }

    if facing_raise {
        if tier >= 0.80 {
            return s.raise_to((s.current_bet * 3) as f64);
        }
        // A light 3-bet, more often against someone who folds to them
        if tier >= 0.42 && chance.random() < if ctx.combined_fold > 0.5 { 0.30 } else { 0.18 } {
            return s.raise_to((s.current_bet * 3) as f64);
        }
        return if tier >= 0.30 || (tier >= 0.18 && owed < pot * 0.35) { Call } else { Fold };
    }

    // First in: raise almost anything, and half of the rest from the button or small blind to steal the blinds
    if tier >= 0.18 || (matches!(s.pos, Label::Btn | Label::Sb) && chance.random() < 0.50) {
        return s.raise_to(if tier >= 0.18 { bb * 2.5 } else { ((bb * 2.2) as i64) as f64 });
    }

    if s.can_check {
        return Check;
    }

    if s.owed <= s.big_blind { Call } else { Fold } // Complete the small blind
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

    // ---- Facing a bet
    if s.owed > 0 {
        let po = owed / (pot + owed);
        let commit_frac = owed.min(eff) / eff;
        let danger = tex.paired || tex.monotone || (tex.connected && s.board.len() >= 4);
        let haircut = if danger && n_opp >= 2 && commit_frac >= 0.3 && eq < 0.85 { 0.06 } else { 0.0 };
        let need = (po + 0.03 + 0.02 * extra).max(if commit_frac >= 0.15 { commit_eq(commit_frac) + haircut } else { 0.0 });

        // A strong hand: raise for value, bigger against someone who calls a lot
        if eq >= 0.72 + 0.03 * extra {
            let agg = s.raise_to(cur + (((0.85 + 0.30 * stt) * (pot + owed)) as i64) as f64);

            if agg == AllIn && eq < commit_eq(1.0) {
                return if eq >= need { Call } else { Fold };
            }

            return agg;
        }

        // Semi-bluff raise a strong draw heads-up, against someone who folds often enough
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

        return Fold;
    }

    // ---- Nothing to call
    let value_thr = 0.60 + 0.04 * extra;

    if eq >= value_thr {
        let mut frac = if tex.wet || stt > 0.6 { 1.1f64.min(0.66 + 0.22 * stt) } else { 0.50 + 0.10 * stt };

        if is_river && eq >= 0.85 && stt > 0.6 && n_opp == 1 {
            frac = 1.25;
        }

        return s.raise_to(((pot * frac) as i64) as f64);
    }

    // Thin value on the river against a calling station
    if is_river && n_opp == 1 && stt > 0.60 && (0.54..value_thr).contains(&eq) {
        return s.raise_to(((pot * 0.45) as i64) as f64);
    }

    // Bluff or semi-bluff heads-up before the river
    if !is_river && n_opp == 1 {
        let has_draw = dr.fd || dr.oesd || dr.gut || dr.over >= 2 || dr.bdfd;
        let range_adv = tex.high && pos > 0.55;
        let ev_bluff = cf * pot - (1.0 - cf) * pot * (0.55 + 0.10 * pos);

        if (has_draw || range_adv) && (ev_bluff > 0.0 || eq >= 0.38) && cf >= BARREL_FOLD_GATE && chance.random() < 0.66 {
            return s.raise_to(((pot * (0.5 + 0.1 * pos)) as i64) as f64);
        }
    }

    // River bluff with an ace against a folder
    if is_river && n_opp == 1 && cf > 0.58 && eq < 0.30 && has_ace_blocker(&s.cards) && cf * pot - (1.0 - cf) * (pot * 0.6) > 0.0 && chance.random() < 0.55 {
        return s.raise_to(((pot * 0.6) as i64) as f64);
    }

    Check
}

impl Bot for BayesReader {
    fn act(&mut self, v: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        self.tracker.observe(v);
        let s = Spot::new(v, &self.tracker);
        let ctx = self.context(v, &s);
        let decision = if s.street == 0 { preflop(&s, &ctx, &self.tracker, chance) } else { postflop(&s, &ctx, chance) };
        let (kind, amount) = s.to_action(decision);
        self.tracker.acted(kind, amount, v);
        (kind, amount)
    }
}
