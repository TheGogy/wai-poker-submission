// experiments/common's ranges.py and hands.py, as the bots use them. Cards are fastpoker's (rank * 4 + suit, suits in
// "shdc" order) and a hand is (high rank * 13 + low rank) * 2 + suited, as in tables.rs.

use super::tables::{COMBOS, PREFLOP};
use super::{Blind, PlayerView};
use crate::eval::evaluate;
use crate::game::Rng;
use std::sync::LazyLock;

pub fn rank(card: u8) -> u8 {
    card >> 2
}

pub fn value(card: u8) -> i32 {
    rank(card) as i32 + 2
}

pub fn suit(card: u8) -> u8 {
    card & 3
}

pub fn hand_key(cards: &[u8; 2]) -> usize {
    let (high, low) = (rank(cards[0]).max(rank(cards[1])) as usize, rank(cards[0]).min(rank(cards[1])) as usize);
    (high * 13 + low) * 2 + (suit(cards[0]) == suit(cards[1]) && high != low) as usize
}

// A hand written as Python's tables write it: "AKs", "AKo" or "AK" for offsuit, and "AA"
pub fn parse_hand(text: &str) -> usize {
    let index = |c: u8| "23456789TJQKA".bytes().position(|r| r == c).unwrap();
    let (a, b) = (index(text.as_bytes()[0]), index(text.as_bytes()[1]));
    (a.max(b) * 13 + a.min(b)) * 2 + text.ends_with('s') as usize
}

pub fn is_pair(key: usize) -> bool {
    key / 2 / 13 == key / 2 % 13
}

pub fn hand_rank(cards: &[u8; 2]) -> f64 {
    PREFLOP[hand_key(cards)]
}

// Each combo's twentieth of all combos (ranges.BUCKET) and share of combos stronger than it (pool/noisy.py's STRONGER),
// both from the first combo with the same hand rank, as Python keys them by the rank
pub struct ComboInfo {
    pub score: [f64; 1326],
    pub bucket: [usize; 1326],
    pub key_bucket: [usize; 338],
    pub key_stronger: [f64; 338],
}

pub static INFO: LazyLock<ComboInfo> = LazyLock::new(|| {
    let mut info = ComboInfo { score: [0.0; 1326], bucket: [0; 1326], key_bucket: [0; 338], key_stronger: [0.0; 338] };
    let mut firsts: Vec<(f64, usize)> = Vec::new();

    for (index, &(a, b)) in COMBOS.iter().enumerate() {
        let score = hand_rank(&[a, b]);
        let first = match firsts.iter().find(|(s, _)| *s == score) {
            Some(&(_, first)) => first,
            None => {
                firsts.push((score, index));
                index
            }
        };
        info.score[index] = score;
        info.bucket[index] = first * 20 / 1326;
    }

    for (key, &score) in PREFLOP.iter().enumerate() {
        if let Some(&(_, first)) = firsts.iter().find(|(s, _)| *s == score) {
            info.key_bucket[key] = first * 20 / 1326;
            info.key_stronger[key] = first as f64 / 1326.0;
        }
    }

    info
});

// ranges.position: 0 for the first to act after the button, up to 1 on the button. Heads-up, the button is 1 and the big blind 0.25.
pub fn position(players: &[PlayerView], me: usize) -> f64 {
    let n = players.len().max(1);
    let small = players.iter().position(|p| p.blind == Some(Blind::Small)).unwrap_or(0);
    let button = if n == 2 { small } else { (small + n - 1) % n };

    if n == 2 {
        return if me == button { 1.0 } else { 0.25 };
    }

    1.0 - ((button + n - me) % n) as f64 / (n - 1) as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Ep,
    Mp,
    Co,
    Btn,
    Sb,
    Bb,
}

// hands.get_position_label, counted back from the big blind
pub fn position_label(seat: usize, players: &[PlayerView]) -> Label {
    use Label::*;
    let n = players.len();

    if n <= 1 {
        return Btn;
    }

    let six = [Ep, Mp, Co, Btn, Sb, Bb];
    let labels: Vec<Label> = match n {
        2 => vec![Btn, Bb],
        3 => vec![Btn, Sb, Bb],
        4 => vec![Co, Btn, Sb, Bb],
        5 => vec![Ep, Co, Btn, Sb, Bb],
        _ => std::iter::repeat_n(Ep, n - 6).chain(six).collect(),
    };
    let big = players.iter().position(|p| p.blind == Some(Blind::Big)).unwrap_or(n - 1);
    labels[n - 1 - (big + n - seat) % n]
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Texture {
    pub paired: bool,
    pub monotone: bool,
    pub connected: bool,
    pub high: bool,
    pub wet: bool,
}

pub fn board_texture(board: &[u8]) -> Texture {
    let mut t = Texture::default();

    if board.len() < 3 {
        return t;
    }

    let ranks: Vec<i32> = board.iter().map(|&c| value(c)).collect();
    let top_suit = (0..4).map(|s| board.iter().filter(|&&c| suit(c) == s).count()).max().unwrap();
    t.paired = ranks.iter().any(|r| ranks.iter().filter(|&x| x == r).count() >= 2);
    t.monotone = top_suit >= 3;
    let twotone = !t.monotone && top_suit == 2;
    let mut unique = ranks.clone();
    unique.sort();
    unique.dedup();
    let span = if unique.len() > 1 { unique[unique.len() - 1] - unique[0] } else { 0 };
    let gaps = unique.windows(2).filter(|w| w[1] - w[0] <= 2).count();
    t.connected = (span <= 4 && unique.len() >= 3) || gaps >= 2;
    t.high = *ranks.iter().max().unwrap() >= 12;
    t.wet = t.monotone || twotone || t.connected;
    t
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Draws {
    pub nut_fd: bool,
    pub fd: bool,
    pub oesd: bool,
    pub gut: bool,
    pub over: usize,
    pub combo: bool,
    pub bdfd: bool,
}

pub fn draw_class(hole: &[u8; 2], board: &[u8]) -> Draws {
    let mut d = Draws::default();

    if board.len() < 3 || board.len() > 4 {
        return d;
    }

    let cards: Vec<u8> = hole.iter().chain(board).copied().collect();

    for s in 0..4 {
        let count = cards.iter().filter(|&&c| suit(c) == s).count();
        let mine = hole.iter().any(|&c| suit(c) == s);

        if count == 4 && mine {
            d.fd = true;
            let my_high = hole.iter().filter(|&&c| suit(c) == s).map(|&c| value(c)).max().unwrap_or(0);
            let board_high = board.iter().filter(|&&c| suit(c) == s).map(|&c| value(c)).max().unwrap_or(0);

            if my_high == 14 || (my_high > board_high && my_high >= 13) {
                d.nut_fd = true;
            }
        }

        if count == 3 && mine {
            d.bdfd = true;
        }
    }

    let mut values: Vec<i32> = cards.iter().map(|&c| value(c)).collect();

    if values.contains(&14) {
        values.push(1);
    }

    values.sort();
    values.dedup();
    let (mut run, mut best) = (1, 1);

    for w in values.windows(2) {
        if w[1] - w[0] == 1 {
            run += 1;
            best = best.max(run);
        } else {
            run = 1;
        }
    }

    let hole_values: Vec<i32> = hole.iter().map(|&c| value(c)).collect();

    if best >= 4 {
        d.oesd = true; // shortcut (from the original): any four in a row counts, even if the board makes them all
    } else if values.len() >= 4 {
        for low in values[0]..values[values.len() - 1] - 3 {
            let window = low..low + 5;
            let inside = values.iter().filter(|v| window.contains(v)).count();

            if inside == 4 && hole_values.iter().any(|v| window.contains(v)) {
                d.gut = true;
                break;
            }
        }
    }

    let board_max = board.iter().map(|&c| value(c)).max().unwrap_or(0);
    d.over = hole_values.iter().filter(|&&v| v > board_max).count();
    d.combo = d.fd && (d.oesd || d.gut);
    d
}

pub fn has_ace_blocker(cards: &[u8; 2]) -> bool {
    cards.iter().any(|&c| value(c) == 14)
}

pub const BAND: f64 = 0.14; // A range takes in hands from this far below its center

// ranges.range_center, from Tracker.log
pub fn range_center(log: &[(usize, super::tracker::Act, bool)], seat: usize, agg: f64, station: f64) -> f64 {
    use super::tracker::Act;
    let (mut raised, mut reraised, mut called) = (false, false, false);

    for &(who, kind, all_in) in log {
        if who != seat {
            continue;
        }

        if kind == Act::Raise {
            reraised = reraised || raised || all_in;
            raised = true;
        } else if kind == Act::Call {
            called = true;
        }
    }

    let mut c = if reraised { 0.62 } else if raised { 0.55 } else if called { 0.40 } else { 0.22 };
    c += 0.06 * (agg - 0.5);
    c -= 0.12 * (station - 0.45);
    c.clamp(0.0, 0.68)
}

// ranges.monte_carlo: our chance of winning against opponents with ranges around centers, or spread as hists say (at
// most 4 of them). Each combo in a range is drawn as often as Python's pool lists it.
// shortcut: no time budget, only the cap on samples, which Rust reaches in well under a millisecond
pub fn monte_carlo(rng: &mut Rng, hole: &[u8; 2], board: &[u8], centers: &[f64], aggs: &[f64], max_sims: usize, hists: Option<&[[f64; 20]]>) -> f64 {
    let n_opp = centers.len().min(4);

    if n_opp == 0 {
        return 1.0;
    }

    let known: u64 = hole.iter().chain(board).fold(0, |m, &c| m | 1 << c);
    let board_values: Vec<i32> = board.iter().map(|&c| value(c)).collect();
    let info = &*INFO;
    let mut pools: Vec<(Vec<u64>, Vec<u32>)> = Vec::with_capacity(n_opp); // Each combo, and the running total of how often it's drawn

    for k in 0..n_opp {
        let (mut combos, mut totals, mut total) = (Vec::new(), Vec::new(), 0u32);

        for (index, &(a, b)) in COMBOS.iter().enumerate() {
            let mask = 1u64 << a | 1u64 << b;

            if mask & known != 0 {
                continue;
            }

            let mut weight = match hists {
                Some(hists) => hists[k][info.bucket[index]] * 12.0,
                None => info.score[index] - (centers[k] - BAND),
            };

            if weight <= 0.0 {
                continue;
            }

            if !board_values.is_empty() && aggs[k] > 0.5 {
                let (r1, r2) = (value(a), value(b));

                if board_values.contains(&r1) || board_values.contains(&r2) || r1 == r2 {
                    weight *= 1.0 + 0.8 * (aggs[k] - 0.5);
                }
            }

            total += (weight * 60.0) as u32 + 1;
            combos.push(mask);
            totals.push(total);
        }

        if combos.is_empty() {
            return 0.5;
        }

        pools.push((combos, totals));
    }

    let remaining: Vec<u8> = (0..52).filter(|&c| known >> c & 1 == 0).collect();
    let need_board = 5 - board.len();

    if need_board + 2 * n_opp > remaining.len() {
        return 0.5;
    }

    let cap = 140.max((max_sims as f64 / (1.0 + 0.6 * (n_opp as f64 - 1.0))) as usize);
    let (mut wins, mut sims, mut tries) = (0.0, 0, 0);
    let mut cards = [0u8; 7];

    while sims < cap && tries < 20 * cap {
        tries += 1;
        let mut used = 0u64;
        let mut holes = [0u64; 4];
        let mut dealt = 0;

        'pools: for (combos, totals) in &pools {
            // Retry a few times for a combo that doesn't share a card with the others
            for _ in 0..6 {
                let pick = rng.below(*totals.last().unwrap() as usize) as u32;
                let combo = combos[totals.partition_point(|&t| t <= pick)];

                if combo & used == 0 {
                    used |= combo;
                    holes[dealt] = combo;
                    dealt += 1;
                    continue 'pools;
                }
            }

            break;
        }

        if dealt < n_opp {
            continue;
        }

        // The rest of the board, uniformly from the cards nobody holds, by drawing again on any that's taken
        cards[2..2 + board.len()].copy_from_slice(board);

        for slot in cards[2 + board.len()..].iter_mut() {
            *slot = loop {
                let card = remaining[rng.below(remaining.len())];

                if used >> card & 1 == 0 {
                    break card;
                }
            };
            used |= 1 << *slot;
        }

        cards[..2].copy_from_slice(hole);
        let mine = evaluate(&cards);
        let best = holes[..n_opp]
            .iter()
            .map(|&h| {
                cards[0] = h.trailing_zeros() as u8;
                cards[1] = 63 - h.leading_zeros() as u8;
                evaluate(&cards)
            })
            .max()
            .unwrap();

        wins += if mine > best { 1.0 } else if mine == best { 0.5 } else { 0.0 };
        sims += 1;
    }

    wins / sims.max(1) as f64
}

pub fn preflop_commit_threshold(commit_bb: f64) -> f64 {
    if commit_bb <= 4.0 {
        0.50
    } else if commit_bb >= 100.0 {
        0.78
    } else {
        0.50 + (commit_bb - 4.0) / 96.0 * (0.78 - 0.50)
    }
}

pub fn postflop_commit_eq(commit_frac: f64, n_opp: usize, floor: f64, stackoff: f64, tax: f64) -> f64 {
    let base = if commit_frac >= 0.85 {
        stackoff
    } else if commit_frac >= 0.55 {
        0.545
    } else if commit_frac >= 0.30 {
        0.52
    } else if commit_frac >= 0.15 {
        0.50
    } else {
        floor
    };
    base + tax + 0.040 * (n_opp as f64 - 1.0)
}
