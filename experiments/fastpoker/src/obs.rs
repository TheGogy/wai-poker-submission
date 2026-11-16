// What the player to act sees, as fixed size arrays for a network, and a small set of discrete actions, as in AlphaHoldem.
//
// Everything here can be worked out by a Python bot from the GameStates it is given, so a policy trained on it can be played
// in the competition: experiments/common/policy_net.py does that, and experiments/tests/test_fastpoker.py checks they agree.
//
// cards: CARD_PLANES planes (0 or 1, as u8) of 4 suits by 13 ranks: hole cards, flop, turn, river, the whole board, and hole cards with board.
// feats: SEAT_FEATS for each of the first MAX_SEATS players dealt in, starting with the player to act and going round the
//        table (missing players are zeros), then GLOBAL_FEATS, the last of them our peak as we've seen it, then OPP_FEATS
//        for each of the same players: what a Tracker has seen them do all match (see opponent). Chips are in big blinds.
// mask:  which of the actions make sense: fold, check or call, a raise for each pot fraction, then all in.
// extra (only with VecEnv's extra, for alphaholdem.py --reads): what a player works out before deciding, which a network
//        would otherwise have to learn to: HAND_FEATS on our hand and the spot (see hand), then SHOWN_FEATS for each of
//        the same players as feats, on the hands they have shown down (see Showdowns).

use crate::bots::hands::monte_carlo_equity;
use crate::bots::ranges::{board_texture, draw_class, hand_key, hand_rank};
use crate::bots::tracker::{Act, Tracker, PRE, PRE_RAISED, SHOVE};
use crate::eval::evaluate;
use crate::game::{Blind, HandRecord, Kind, Match, Rng};
use std::sync::LazyLock;

pub const MAX_SEATS: usize = 8;
pub const CARD_PLANES: usize = 6;
pub const CARDS_LEN: usize = CARD_PLANES * 4 * 13;
pub const SEAT_FEATS: usize = 12;
pub const GLOBAL_FEATS: usize = 11;
pub const OPP_FEATS: usize = 35;
pub const FEATS_LEN: usize = MAX_SEATS * SEAT_FEATS + GLOBAL_FEATS + MAX_SEATS * OPP_FEATS;

pub const HAND_FEATS: usize = 26;
pub const SHOWN_FEATS: usize = 13;
pub const EXTRA_LEN: usize = HAND_FEATS + MAX_SEATS * SHOWN_FEATS;
const SAMPLES: usize = 200; // For an equity after the flop: within 0.035 of it, two times in three

pub const FRACTIONS: [f64; 4] = [0.5, 0.75, 1.0, 2.0]; // The raises a network chooses from, as shares of the pot

pub const FOLD: usize = 0;
pub const CALL: usize = 1;

pub fn num_actions(fractions: &[f64]) -> usize {
    3 + fractions.len()
}

// A raise by this share of the pot after calling, so 1.0 is a pot-sized raise
fn pot_raise(game: &Match, fraction: f64) -> i64 {
    let to_call = game.current_bet - game.seats[game.to_act.unwrap()].bet;
    ((fraction * (game.pot + to_call) as f64).round() as i64).max(1)
}

pub fn to_action(game: &Match, fractions: &[f64], action: usize) -> (Kind, i64) {
    match action {
        FOLD => (Kind::Fold, 0),
        CALL => (Kind::Call, 0),
        _ if action - 2 < fractions.len() => (Kind::Raise, pot_raise(game, fractions[action - 2])),
        _ => (Kind::Raise, game.raise_room().1.max(1)),
    }
}

// What the player to act's Tracker (which has seen this turn) has on the player in its seat, a dealt player's index:
// hands seen, the shares of them with a vpip, a pfr and a 3-bet, the share of 3-bets folded to and their count, then
// for each context (pre, pre_raised, post, post_bet) the actions in it and the share of each kind (fold, check, call,
// raise, shove), then the big blinds raised by on average preflop and after, and this hand's raises and calls, and
// whether they made the last raise preflop. Ours are zeros but that last.
fn opponent(tracker: &Tracker, seat: usize, out: &mut [f32]) {
    let rate = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let st = tracker.stats(seat);
    let hands = st.vpip_opp as f64;
    let mut values = vec![hands, rate(st.vpip as f64, hands), rate(st.pfr as f64, hands), rate(st.three_bet as f64, hands),
                          rate(st.fold_to_3bet as f64, st.fold_to_3bet_opp as f64), st.fold_to_3bet_opp as f64];
    let mut raises = [0.0; 2];

    for (context, counts) in st.context.iter().enumerate() {
        let total = counts.iter().sum::<u32>() as f64;
        values.push(total);
        values.extend(counts.iter().map(|&count| rate(count as f64, total)));
        raises[(context != PRE && context != PRE_RAISED) as usize] += (counts[Act::Raise as usize] + counts[SHOVE]) as f64;
    }

    values.extend([rate(st.raise_bb[0], raises[0]), rate(st.raise_bb[1], raises[1])]);
    let mine = tracker.log.iter().filter(|&&(who, _, _)| who == seat);
    values.push(mine.clone().filter(|&&(_, kind, _)| kind == Act::Raise).count() as f64);
    values.push(mine.filter(|&&(_, kind, _)| kind == Act::Call).count() as f64);
    values.push((tracker.preflop_raisers.last() == Some(&seat)) as u8 as f64);

    for (out, value) in out.iter_mut().zip(values) {
        *out = value as f32;
    }
}

// The seats of the first MAX_SEATS players dealt in, from the player to act round the table: whose features fill each slot
pub fn dealt_order(game: &Match) -> impl Iterator<Item = usize> + '_ {
    let (actor, n) = (game.to_act.expect("Nobody is to act"), game.seats.len());
    (0..n).map(move |offset| (actor + offset) % n).filter(|&index| game.seats[index].dealt).take(MAX_SEATS)
}

pub fn observe(game: &Match, tracker: Option<&Tracker>, fractions: &[f64], cards: &mut [u8], feats: &mut [f32], mask: &mut [bool]) {
    let actor = game.to_act.expect("Nobody is to act");
    let me = &game.seats[actor];
    let bb = game.big_blind as f64;
    let chips = |amount: i64| (amount as f64 / bb) as f32;

    cards.fill(0);
    let mut plane = |plane: usize, card: u8| cards[plane * 52 + (card & 3) as usize * 13 + (card >> 2) as usize] = 1;

    for &card in &me.hole {
        plane(0, card);
        plane(5, card);
    }

    for (index, &card) in game.board.iter().enumerate() {
        plane(match index { 0..=2 => 1, 3 => 2, _ => 3 }, card);
        plane(4, card);
        plane(5, card);
    }

    feats.fill(0.0);
    let n = game.seats.len();
    let order: Vec<usize> = (0..n).filter(|&index| game.seats[index].dealt).collect(); // A Tracker's seats

    for (slot, index) in dealt_order(game).enumerate() {
        if let Some(tracker) = tracker {
            let start = MAX_SEATS * SEAT_FEATS + GLOBAL_FEATS + slot * OPP_FEATS;
            opponent(tracker, order.iter().position(|&i| i == index).unwrap(), &mut feats[start..start + OPP_FEATS]);
        }

        let seat = &game.seats[index];
        let out = &mut feats[slot * SEAT_FEATS..(slot + 1) * SEAT_FEATS];
        out[0] = 1.0;
        out[1] = seat.folded as u8 as f32;
        out[2] = (!seat.folded && seat.stack == 0) as u8 as f32;
        out[3] = chips(seat.stack);
        out[4] = chips(seat.bet);
        out[5] = (index == game.button) as u8 as f32;
        out[6] = (seat.blind == Some(Blind::Small)) as u8 as f32;
        out[7] = (seat.blind == Some(Blind::Big)) as u8 as f32;

        for street in 0..=game.street {
            out[8 + street] = chips(if street == game.street { seat.bet } else { seat.street_bets[street] });
        }
    }

    let to_call = game.current_bet - me.bet;
    let out = &mut feats[MAX_SEATS * SEAT_FEATS..MAX_SEATS * SEAT_FEATS + GLOBAL_FEATS];
    out[0] = chips(game.pot);
    out[1] = chips(to_call);
    out[2] = chips(game.min_raise);
    out[3] = chips(game.ante);
    out[4 + game.street] = 1.0;
    out[8] = game.dealt.len() as f32 / MAX_SEATS as f32;
    out[9] = game.live().count() as f32 / MAX_SEATS as f32;
    out[10] = chips(game.seen_peak[actor]); // Added last, so networks trained without it can read the rest as they were

    let (can_raise, most) = game.raise_room();
    mask[FOLD] = to_call > 0;
    mask[CALL] = true;

    for (index, &fraction) in fractions.iter().enumerate() {
        mask[2 + index] = can_raise && game.raise_by(pot_raise(game, fraction)) < most; // Otherwise it is the same as all in
    }

    mask[2 + fractions.len()] = can_raise;
}

// Each starting hand's chance of winning against 1 to MAX_SEATS - 1 random hands, by hand_key
static PREFLOP_EQUITY: LazyLock<Vec<[f32; MAX_SEATS - 1]>> = LazyLock::new(|| {
    let mut table = vec![[0.0; MAX_SEATS - 1]; 338];

    for high in 0..52u8 {
        for low in 0..high {
            let hole = [high, low];
            let row = &mut table[hand_key(&hole)];

            if row[0] == 0.0 {
                for (n_opp, out) in row.iter_mut().enumerate() {
                    *out = monte_carlo_equity(&mut Rng::new(hand_key(&hole) as u64), &hole, &[], n_opp + 1, 4000) as f32;
                }
            }
        }
    }

    table
});

// Works the table out, which takes most of a second
pub fn warm() {
    LazyLock::force(&PREFLOP_EQUITY);
}

// A hand's chance of winning against one random hand, and against n_opp of them. The same cards always give the same
// answer whatever order they come in, so it doesn't flicker between a player's turns on a street, and a Python bot,
// whose GameState has them as sets, gets the same one.
fn equity(hole: &[u8; 2], board: &[u8], n_opp: usize) -> (f32, f32) {
    let n_opp = n_opp.clamp(1, MAX_SEATS - 1);
    let (mut hole, mut board) = (*hole, board.to_vec());
    hole.sort();
    board.sort();
    let (hole, board) = (&hole, &board[..]);

    if board.is_empty() {
        let row = &PREFLOP_EQUITY[hand_key(hole)];
        return (row[0], row[n_opp - 1]);
    }

    let seed = hole.iter().chain(board).fold(n_opp as u64, |seed, &card| seed * 53 + card as u64);
    let one = monte_carlo_equity(&mut Rng::new(seed), hole, board, 1, SAMPLES) as f32;
    (one, if n_opp == 1 { one } else { monte_carlo_equity(&mut Rng::new(seed), hole, board, n_opp, SAMPLES) as f32 })
}

// What the player to act can work out about their hand and the spot, each from 0 to 1: their equity against one random
// hand and against one for each player left in, the starting hand's rank, the hand made so far (a flag for each of
// eval's 9 categories), draws (flush, nut flush, open-ended, gutshot, overcards, backdoor flush), the board (paired,
// three of a suit, connected), the pot odds, the smaller of our stack and the biggest against us as a share of it and
// the pot, the share of our stack a call costs, the share of the players who act after us on later streets, and how far
// through the blind level we are.
fn hand(game: &Match, out: &mut [f32]) {
    let actor = game.to_act.expect("Nobody is to act");
    let me = &game.seats[actor];
    let others = || game.live().filter(move |&index| index != actor);
    (out[0], out[1]) = equity(&me.hole, &game.board, others().count());
    out[2] = hand_rank(&me.hole) as f32;
    out[3 + (evaluate(&[&me.hole[..], &game.board].concat()) >> 20).min(8) as usize] = 1.0;

    let draws = draw_class(&me.hole, &game.board);
    out[12] = draws.fd as u8 as f32;
    out[13] = draws.nut_fd as u8 as f32;
    out[14] = draws.oesd as u8 as f32;
    out[15] = draws.gut as u8 as f32;
    out[16] = draws.over as f32 / 2.0;
    out[17] = draws.bdfd as u8 as f32;

    let texture = board_texture(&game.board);
    out[18] = texture.paired as u8 as f32;
    out[19] = texture.monotone as u8 as f32;
    out[20] = texture.connected as u8 as f32;

    let to_call = (game.current_bet - me.bet).min(me.stack) as f32;
    let pot = game.pot as f32;
    let behind = (me.stack as f32 - to_call).min(others().map(|index| game.seats[index].stack + game.seats[index].bet - game.current_bet).max().unwrap_or(0) as f32).max(0.0);
    out[21] = to_call / (pot + to_call).max(1.0);
    out[22] = behind / (behind + pot + to_call).max(1.0);
    out[23] = to_call / (me.stack as f32).max(1.0);

    let place = game.dealt.iter().position(|&index| index == actor).unwrap_or(0);
    out[24] = game.dealt[place + 1..].iter().filter(|&&index| !game.seats[index].folded).count() as f32 / (MAX_SEATS - 1) as f32;
    let every = game.rules.blinds_up_every_hands;
    out[25] = if every > 0 { game.hands_at_level as f32 / every as f32 } else { 0.0 };
}

// What everyone at a table has seen each player show down, all match, by seat. SHOWN_FEATS for each: the showdowns they
// showed their cards at and the share of them they came out ahead at, then a count and the mean strength of what they held
// when they went all in before the flop, raised before it, or only called, and on each later street they bet or raised
// on (and the share of those with less than an even chance, so bluffs and thin bets), or only called on. A starting
// hand's strength is its rank, and a later hand's is its equity against one random hand on the board as it was then.
#[derive(Clone, Debug, Default)]
pub struct Showdowns(Vec<[f32; SHOWN_FEATS]>); // Sums, in the order of the features

const LINES: [usize; 5] = [2, 4, 6, 8, 11]; // Where each line's count is, with its sum after it
const BLUFFS: usize = 10;

impl Showdowns {
    pub fn learn(&mut self, record: &HandRecord) {
        for &(seat, hole) in &record.shown {
            if self.0.len() <= seat {
                self.0.resize(seat + 1, [0.0; SHOWN_FEATS]);
            }

            let sums = &mut self.0[seat];
            sums[0] += 1.0;
            let put_in = record.players.iter().find(|player| player.0 == seat).map_or(0, |player| player.4);
            sums[1] += record.won.iter().any(|&(winner, won)| winner == seat && won > put_in) as u8 as f32;

            for street in 0..4 {
                let mine = || record.actions.iter().filter(|action| action.0 == seat && action.1 == street);
                let raised = mine().any(|action| action.2 == Kind::Raise);
                let shown = [0, 3, 4, 5][street];

                if record.board.len() < shown || !mine().any(|action| matches!(action.2, Kind::Raise | Kind::Call)) {
                    continue;
                }

                let (line, strength) = if street > 0 {
                    (3 + !raised as usize, equity(&hole, &record.board[..shown], 1).0)
                } else {
                    (if mine().any(|action| action.4) { 0 } else if raised { 1 } else { 2 }, hand_rank(&hole) as f32)
                };

                sums[LINES[line]] += 1.0;
                sums[LINES[line] + 1] += strength;
                sums[BLUFFS] += (line == 3 && strength < 0.5) as u8 as f32;
            }
        }
    }

    fn write(&self, seat: usize, out: &mut [f32]) {
        let Some(sums) = self.0.get(seat) else { return };
        out.copy_from_slice(sums);
        out[1] /= sums[0].max(1.0);
        out[BLUFFS] /= sums[LINES[3]].max(1.0);

        for at in LINES {
            out[at + 1] /= sums[at].max(1.0);
        }
    }
}

// With ids, each seat's place in the showdowns, for a table whose players are known by something other than their seats
pub fn extra(game: &Match, showdowns: &Showdowns, ids: Option<&[usize]>, out: &mut [f32]) {
    out.fill(0.0);
    hand(game, &mut out[..HAND_FEATS]);

    for (slot, seat) in dealt_order(game).enumerate() {
        showdowns.write(ids.map_or(seat, |ids| ids[seat]), &mut out[HAND_FEATS + slot * SHOWN_FEATS..][..SHOWN_FEATS]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Rules;

    #[test]
    fn preflop_view() {
        let mut game = Match::new(3, Rules::default(), 0);
        game.start_hand(None);
        let fractions = [0.5, 1.0];
        let (mut cards, mut feats, mut mask) = (vec![0u8; CARDS_LEN], vec![0.0; FEATS_LEN], vec![false; num_actions(&fractions)]);
        observe(&game, None, &fractions, &mut cards, &mut feats, &mut mask);

        assert_eq!(cards[..52].iter().map(|&c| c as u32).sum::<u32>(), 2);
        assert_eq!(cards[52 * 4..52 * 5].iter().map(|&c| c as u32).sum::<u32>(), 0);
        assert_eq!(feats[3], 100.0); // 200 chips at 1/2, as the first to act preflop with three players is the button
        assert_eq!(feats[5], 1.0);
        assert_eq!(feats[MAX_SEATS * SEAT_FEATS + 1], 1.0); // A big blind to call
        assert_eq!(mask, [true, true, true, true, true]);
        assert_eq!(to_action(&game, &fractions, 3), (Kind::Raise, 5)); // The pot of 3 after calling 2, and a raise by all of it
    }

    #[test]
    fn extra_view() {
        // Aces before the flop are a big favourite, and less of one against more hands
        let (one, many) = equity(&[48, 49], &[], 7);
        assert!(one > 0.8 && many > 0.3 && many < 0.5, "{one} {many}");
        // The nut flush on the river nearly always wins, and 7-2 with nothing on the board for it mostly doesn't
        assert!(equity(&[48, 44], &[40, 36, 0, 5, 10], 1).0 > 0.95);
        assert!(equity(&[20, 1], &[48, 45, 42, 37, 30], 1).0 < 0.3);

        // Seat 1 raised before the flop with aces, bet the flop with them, and won at the showdown. Seat 0 only called.
        let record = HandRecord {
            number: 1, blinds: (1, 2), ante: 0, players: Vec::new(), board: vec![0, 5, 10, 15, 21],
            actions: vec![(1, 0, Kind::Raise, 6, false), (0, 0, Kind::Call, 6, false), (0, 1, Kind::Check, 0, false), (1, 1, Kind::Raise, 8, false), (0, 1, Kind::Call, 8, false)],
            shown: vec![(1, [48, 49]), (0, [24, 30])], won: vec![(1, 28)],
        };
        let mut showdowns = Showdowns::default();
        showdowns.learn(&record);
        showdowns.learn(&record);
        let mut out = [0.0; SHOWN_FEATS];
        showdowns.write(1, &mut out);
        assert_eq!((out[0], out[1], out[2], out[4], out[6], out[8], out[BLUFFS], out[11]), (2.0, 1.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0));
        assert!(out[5] > 0.8 && out[9] > 0.7, "{out:?}"); // Both means are of aces
        showdowns.write(0, &mut out);
        assert_eq!((out[0], out[1], out[4], out[6], out[8], out[11]), (2.0, 0.0, 0.0, 2.0, 0.0, 2.0));

        let mut game = Match::new(3, Rules::default(), 0);
        game.start_hand(None);
        let mut out = vec![0.0; EXTRA_LEN];
        extra(&game, &showdowns, None, &mut out);
        assert!(out[..HAND_FEATS].iter().all(|x| (0.0..=1.0).contains(x)), "{out:?}");
        assert_eq!(out[21], 0.4); // 2 to call into a pot of 3
        assert_eq!(out[24], 0.0); // The button acts last after the flop
        assert_eq!(out[HAND_FEATS], 0.0); // The button is seat 2, who has shown nothing, then seats 0 and 1
        assert_eq!((out[HAND_FEATS + SHOWN_FEATS], out[HAND_FEATS + 2 * SHOWN_FEATS]), (2.0, 2.0));
    }
}
