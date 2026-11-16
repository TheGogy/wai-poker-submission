// experiments/common/hands.py: hand classes, draws and board texture, as rulebook, bully and simple use them, and
// Monte Carlo equity against random hands. A rank here is hands.py's RANK_NUM, 2 up to 14 for an ace.

use super::ranges::{suit, value};
use crate::eval::evaluate;
use crate::game::Rng;

// hands.monte_carlo_equity: our chance of winning against n_opp random hands
// shortcut: no time budget, only the samples, which Rust gets through in well under a millisecond
pub fn monte_carlo_equity(rng: &mut Rng, hole: &[u8; 2], board: &[u8], n_opp: usize, samples: usize) -> f64 {
    let known: u64 = hole.iter().chain(board).fold(0, |m, &c| m | 1 << c);
    let mut live: Vec<u8> = (0..52).filter(|&c| known & 1 << c == 0).collect();
    let need_board = 5 - board.len();
    let need = need_board + 2 * n_opp;

    if live.len() < need || samples == 0 {
        return 0.5;
    }

    let mut cards: Vec<u8> = hole.iter().chain(board).copied().collect();
    cards.resize(7, 0);
    let mut theirs = [0u8; 7];
    let mut wins = 0.0;

    for _ in 0..samples {
        // The first `need` cards of a partial shuffle
        for i in 0..need {
            let j = i + rng.below(live.len() - i);
            live.swap(i, j);
        }

        cards[2 + board.len()..].copy_from_slice(&live[..need_board]);
        let mine = evaluate(&cards);
        theirs[2..].copy_from_slice(&cards[2..]);
        let best = (0..n_opp)
            .map(|k| {
                theirs[0] = live[need_board + 2 * k];
                theirs[1] = live[need_board + 2 * k + 1];
                evaluate(&theirs)
            })
            .max()
            .unwrap_or(0);

        wins += if mine > best { 1.0 } else if mine == best { 0.5 } else { 0.0 };
    }

    wins / samples as f64
}

fn rank_counts(board: &[u8]) -> [u8; 15] {
    let mut counts = [0; 15];
    board.iter().for_each(|&c| counts[value(c) as usize] += 1);
    counts
}

fn suit_counts(board: &[u8]) -> [u8; 4] {
    let mut counts = [0; 4];
    board.iter().for_each(|&c| counts[suit(c) as usize] += 1);
    counts
}

fn top_suit(board: &[u8]) -> u8 {
    suit_counts(board).into_iter().max().unwrap()
}

pub fn board_high_card(board: &[u8]) -> i32 {
    board.iter().map(|&c| value(c)).max().unwrap_or(0)
}

pub fn board_is_paired(board: &[u8]) -> bool {
    rank_counts(board).iter().any(|&n| n >= 2)
}

pub fn board_is_monotone(board: &[u8]) -> bool {
    board.len() >= 3 && top_suit(board) >= 3
}

fn board_connectedness(board: &[u8]) -> f64 {
    if board.len() < 2 {
        return 0.0;
    }

    let mut nums: Vec<i32> = board.iter().map(|&c| value(c)).collect();
    nums.sort();
    nums.dedup();
    let gaps = nums.windows(2).filter(|w| w[1] - w[0] <= 2).count();
    gaps as f64 / (nums.len() - 1).max(1) as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texture {
    Dry,
    SemiWet,
    Wet,
}

pub fn board_texture_class(board: &[u8]) -> Texture {
    if board.len() < 3 {
        return Texture::Dry;
    }

    let conn = board_connectedness(board);
    let mut wetness = 0;

    if board_is_monotone(board) {
        wetness += 3;
    } else if top_suit(board) == 2 {
        wetness += 1;
    }

    if conn > 0.6 {
        wetness += 2;
    } else if conn > 0.3 {
        wetness += 1;
    }

    if board_is_paired(board) {
        wetness -= 1;
    }

    match wetness {
        3.. => Texture::Wet,
        1.. => Texture::SemiWet,
        _ => Texture::Dry,
    }
}

// From 0 to 1, how scary and coordinated the board is
pub fn board_scariness(board: &[u8]) -> f64 {
    if board.len() < 3 {
        return 0.0;
    }

    let mut score = match top_suit(board) {
        4.. => 0.4,
        3 => 0.25,
        2 => 0.1,
        _ => 0.0,
    };
    score += board_connectedness(board) * 0.3;

    if board_is_paired(board) {
        score += 0.1;
    }

    if rank_counts(board).iter().any(|&n| n >= 3) {
        score += 0.15;
    }

    if board_high_card(board) >= 12 {
        score += 0.05;
    }

    score.min(1.0)
}

// Our cards and the board's of each suit
fn suited(hole: &[u8; 2], board: &[u8], s: u8) -> (usize, usize) {
    (hole.iter().filter(|&&c| suit(c) == s).count(), board.iter().filter(|&&c| suit(c) == s).count())
}

pub fn has_flush_draw(hole: &[u8; 2], board: &[u8]) -> bool {
    board.len() < 5 && (0..4).any(|s| matches!(suited(hole, board, s), (mine @ 1.., theirs) if mine + theirs == 4))
}

pub fn has_made_flush(hole: &[u8; 2], board: &[u8]) -> bool {
    (0..4).any(|s| matches!(suited(hole, board, s), (mine @ 1.., theirs) if mine + theirs >= 5))
}

pub fn has_nut_flush_draw(hole: &[u8; 2], board: &[u8]) -> bool {
    has_flush_draw(hole, board)
        && (0..4).any(|s| {
            let (mine, theirs) = suited(hole, board, s);
            mine >= 1 && mine + theirs == 4 && hole.iter().any(|&c| suit(c) == s && value(c) == 14)
        })
}

// The ranks among cards as bits, with an ace low as well
fn rank_set(cards: impl Iterator<Item = u8>) -> u16 {
    let set = cards.fold(0u16, |m, c| m | 1 << value(c));
    set | (set >> 14 & 1) << 1
}

const fn window(start: u32) -> u16 {
    0b11111 << start
}

// (open-ended, gutshot)
pub fn has_straight_draw(hole: &[u8; 2], board: &[u8]) -> (bool, bool) {
    if board.len() >= 5 {
        return (false, false);
    }

    let (all, mine) = (rank_set(hole.iter().chain(board).copied()), rank_set(hole.iter().copied()));
    let (mut oesd, mut gutshot) = (false, false);

    for start in 1..11 {
        let overlap = all & window(start);

        if overlap.count_ones() == 4 && mine & window(start) != 0 {
            let missing = (window(start) & !overlap).trailing_zeros();

            if missing == start || missing == start + 4 {
                oesd = true;
            } else {
                gutshot = true;
            }
        }
    }

    (oesd, gutshot)
}

pub fn has_made_straight(hole: &[u8; 2], board: &[u8]) -> bool {
    let (all, mine) = (rank_set(hole.iter().chain(board).copied()), rank_set(hole.iter().copied()));
    (1..11).any(|start| all & window(start) == window(start) && mine & window(start) != 0)
}

pub fn count_overcards(hole: &[u8; 2], board: &[u8]) -> usize {
    if board.is_empty() {
        return 2;
    }

    hole.iter().filter(|&&c| value(c) > board_high_card(board)).count()
}

pub fn has_top_pair(hole: &[u8; 2], board: &[u8]) -> bool {
    !board.is_empty() && hole.iter().any(|&c| value(c) == board_high_card(board))
}

fn has_second_pair(hole: &[u8; 2], board: &[u8]) -> bool {
    if board.len() < 2 {
        return false;
    }

    let mut ranks: Vec<i32> = board.iter().map(|&c| value(c)).collect();
    ranks.sort_by(|a, b| b.cmp(a));
    hole.iter().any(|&c| value(c) == ranks[1]) && !has_top_pair(hole, board)
}

pub fn has_overpair(hole: &[u8; 2], board: &[u8]) -> bool {
    !board.is_empty() && value(hole[0]) == value(hole[1]) && value(hole[0]) > board_high_card(board)
}

pub fn has_two_pair_plus(hole: &[u8; 2], board: &[u8]) -> bool {
    if board.is_empty() {
        return false;
    }

    let counts = rank_counts(board);
    let matched = hole.iter().filter(|&&c| counts[value(c) as usize] > 0).count();
    matched >= 2 || (value(hole[0]) == value(hole[1]) && board_is_paired(board))
}

pub fn has_set(hole: &[u8; 2], board: &[u8]) -> bool {
    value(hole[0]) == value(hole[1]) && board.iter().any(|&c| value(c) == value(hole[0]))
}

pub fn has_blockers(hole: &[u8; 2], board: &[u8]) -> bool {
    if board.is_empty() {
        return false;
    }

    if board.iter().any(|&c| value(c) == 14) && hole.iter().any(|&c| value(c) == 14) {
        return true;
    }

    let counts = suit_counts(board);

    if hole.iter().any(|&c| counts[suit(c) as usize] >= 3 && value(c) >= 12) {
        return true;
    }

    board_connectedness(board) > 0.5 && hole.iter().any(|&c| value(c) >= 10)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Monster,
    VeryStrong,
    Strong,
    Medium,
    Drawing,
    WeakDraw,
    Marginal,
    Air,
}

pub fn classify_hand_strength(hole: &[u8; 2], board: &[u8], equity: f64) -> Class {
    use Class::*;

    if equity >= 0.88 || has_made_flush(hole, board) || (has_made_straight(hole, board) && equity > 0.75) {
        return Monster;
    }

    if has_set(hole, board) || (has_two_pair_plus(hole, board) && equity > 0.65) {
        return VeryStrong;
    }

    let top_pair = has_top_pair(hole, board);

    if has_overpair(hole, board) || (top_pair && equity > 0.60) {
        return Strong;
    }

    if top_pair || (has_second_pair(hole, board) && equity > 0.50) {
        return Medium;
    }

    let (oesd, gutshot) = has_straight_draw(hole, board);

    if has_flush_draw(hole, board) || oesd {
        Drawing
    } else if gutshot {
        WeakDraw
    } else if equity > 0.40 {
        Marginal
    } else {
        Air
    }
}

// What each kind of draw or made hand adds to (or takes off) implied_odds_mult: rulebook_params.IMPLIED_ODDS
pub struct ImpliedOdds {
    pub nut_flush: f64,
    pub flush: f64,
    pub monotone: f64,
    pub open_ender: f64,
    pub gutshot: f64,
    pub set: f64,
    pub weak_kicker: f64,
    pub overpair_wet: f64,
}

pub fn implied_odds_mult(hole: &[u8; 2], board: &[u8], river: bool, stack: i64, pot: i64, io: &ImpliedOdds) -> f64 {
    if river {
        return 1.0;
    }

    let depth = (stack as f64 / pot.max(1) as f64 / 3.0).min(1.0);
    let (oesd, gutshot) = has_straight_draw(hole, board);
    let mut mult = 1.0;

    if has_flush_draw(hole, board) {
        if has_nut_flush_draw(hole, board) {
            mult += io.nut_flush * depth;
        } else {
            mult += io.flush * depth;

            if board_is_monotone(board) {
                mult += io.monotone;
            }
        }
    }

    if oesd {
        mult += io.open_ender * depth;
    } else if gutshot {
        mult += io.gutshot * depth;
    }

    if has_set(hole, board) {
        mult += io.set * (stack as f64 / pot.max(1) as f64 / 4.0).min(1.0);
    }

    if has_top_pair(hole, board) && !has_two_pair_plus(hole, board) && hole.iter().map(|&c| value(c)).min().unwrap() <= 8 {
        mult += io.weak_kicker;
    }

    if has_overpair(hole, board) && board_texture_class(board) == Texture::Wet {
        mult += io.overpair_wet;
    }

    mult.max(0.5)
}
