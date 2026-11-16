// Our Python bots in Rust, to train against: examples/, experiments/pool/, and experiments/shallow's bots.
// Each sees a View, which holds what its GameState would, and plays as the Python bot does, line for line.
//
// Their chance (Monte Carlo equity, and every random number) comes through a Chance. Dice is the real one. Fake gives
// numbers worked out from a counter and from the equity's inputs, as tests/test_rust_bots.py's stand-ins for random
// and monte_carlo do in Python, so the two can be checked action for action.

pub mod bayes;
pub mod bully;
pub mod gto;
pub mod hands;
pub mod lean;
pub mod neural;
pub mod notes;
pub mod ranger;
pub mod ranges;
pub mod rulebook;
pub mod simple;
pub mod spot;
pub mod tables;
pub mod tracker;

pub use crate::game::Blind;
use crate::game::{HandRecord, Kind, Match, Move, Rng};

#[derive(Clone, Debug)]
pub struct PlayerView {
    pub id: u64,
    pub blind: Option<Blind>,
    pub folded: bool,
    pub stack: i64,
    pub bet: i64,
}

// A GameState: the players dealt in, in seat order, and which of them we are
#[derive(Clone, Debug)]
pub struct View {
    pub players: Vec<PlayerView>,
    pub me: usize,
    pub hole: [u8; 2],
    pub board: Vec<u8>,
    pub pot: i64,
    pub small_blind: i64,
    pub big_blind: i64,
    pub min_raise: i64,
    pub ante: i64,
    pub history: Vec<Move>, // This hand's actions so far
}

impl View {
    // A player's id is their seat, which stays the same all match
    pub fn of(game: &Match, seat: usize) -> View {
        let dealt: Vec<usize> = (0..game.seats.len()).filter(|&index| game.seats[index].dealt).collect();
        let players = dealt.iter().map(|&index| {
            let s = &game.seats[index];
            PlayerView { id: index as u64, blind: s.blind, folded: s.folded, stack: s.stack, bet: s.bet }
        });

        View {
            players: players.collect(),
            me: dealt.iter().position(|&index| index == seat).expect("That seat isn't in this hand"),
            hole: game.seats[seat].hole,
            board: game.board.clone(),
            pot: game.pot,
            small_blind: game.small_blind,
            big_blind: game.big_blind,
            min_raise: game.min_raise,
            ante: game.ante,
            history: game.actions.clone(),
        }
    }

    pub fn my(&self) -> &PlayerView {
        &self.players[self.me]
    }

    pub fn current_bet(&self) -> i64 {
        self.players.iter().map(|p| p.bet).max().unwrap()
    }

    pub fn to_call(&self) -> i64 {
        self.current_bet() - self.my().bet
    }

    pub fn can_be_called(&self) -> bool {
        self.players.iter().enumerate().any(|(index, p)| index != self.me && !p.folded && p.stack > 0)
    }
}

pub trait Chance: Send + Sync {
    fn random(&mut self) -> f64;
    fn gauss(&mut self, mu: f64, sigma: f64) -> f64;
    // ranges.monte_carlo, less its time budget
    fn equity(&mut self, hole: &[u8; 2], board: &[u8], centers: &[f64], aggs: &[f64], max_sims: usize, hists: Option<&[[f64; 20]]>) -> f64;
    // hands.monte_carlo_equity, against n_opp random hands, less its time budget
    fn random_equity(&mut self, hole: &[u8; 2], board: &[u8], n_opp: usize, samples: usize) -> f64;
    // examples/exploiter.py's equity, against a hand from the top share of the starting hands for each width
    fn ranked_equity(&mut self, hole: &[u8; 2], board: &[u8], widths: &[f64], sims: usize) -> f64;

    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    fn choice(&mut self, n: usize) -> usize {
        (self.random() * n as f64) as usize
    }
}

pub struct Dice(pub Rng);

impl Chance for Dice {
    fn random(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let (u, v) = (1.0 - self.random(), self.random()); // Box-Muller, with u in (0, 1] for the log
        mu + sigma * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    fn equity(&mut self, hole: &[u8; 2], board: &[u8], centers: &[f64], aggs: &[f64], max_sims: usize, hists: Option<&[[f64; 20]]>) -> f64 {
        ranges::monte_carlo(&mut self.0, hole, board, centers, aggs, max_sims, hists)
    }

    fn random_equity(&mut self, hole: &[u8; 2], board: &[u8], n_opp: usize, samples: usize) -> f64 {
        // shortcut: at most 1000 samples (about 1.6% of error), as more slows training a lot and Python's time budget
        // stops it short of its samples against many opponents anyway; lift it if these bots need to be exact
        hands::monte_carlo_equity(&mut self.0, hole, board, n_opp, samples.min(1000))
    }

    fn ranked_equity(&mut self, hole: &[u8; 2], board: &[u8], widths: &[f64], sims: usize) -> f64 {
        notes::ranked_equity(&mut self.0, hole, board, widths, sims)
    }
}

// Tests' stand-in for equity: a number in [0.15, 0.85) worked out from every value given
fn fake_hash(values: &[i128]) -> f64 {
    const M: i128 = (1 << 61) - 1;
    let h = values.iter().enumerate().fold(0i128, |h, (i, &v)| (h * 1000003 + v + i as i128).rem_euclid(M));
    0.15 + 0.7 * (h % 10007) as f64 / 10007.0
}

fn sorted(cards: &[u8]) -> impl Iterator<Item = i128> {
    let mut cards = cards.to_vec();
    cards.sort();
    cards.into_iter().map(|c| c as i128)
}

#[derive(Default)]
pub struct Fake(u64);

impl Chance for Fake {
    fn random(&mut self) -> f64 {
        let r = ((self.0 * 7919 + 13) % 1009) as f64 / 1009.0;
        self.0 += 1;
        r
    }

    fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        mu + sigma * (2.0 * self.random() - 1.0)
    }

    fn equity(&mut self, hole: &[u8; 2], board: &[u8], centers: &[f64], aggs: &[f64], max_sims: usize, hists: Option<&[[f64; 20]]>) -> f64 {
        if centers.is_empty() {
            return 1.0;
        }

        let quantise = |v: f64| (v * 1e6 + 0.5).floor() as i128;
        let mut values: Vec<i128> = sorted(hole).chain(sorted(board)).collect();
        values.extend(centers.iter().chain(aggs).map(|&v| quantise(v)));
        values.push(max_sims as i128);
        values.extend(hists.into_iter().flatten().flatten().map(|&v| quantise(v)));
        fake_hash(&values)
    }

    fn random_equity(&mut self, hole: &[u8; 2], board: &[u8], n_opp: usize, samples: usize) -> f64 {
        let values: Vec<i128> = sorted(hole).chain(sorted(board)).chain([n_opp as i128, samples as i128]).collect();
        fake_hash(&values)
    }

    fn ranked_equity(&mut self, hole: &[u8; 2], board: &[u8], widths: &[f64], sims: usize) -> f64 {
        let mut values: Vec<i128> = sorted(hole).chain(sorted(board)).collect();
        values.extend(widths.iter().map(|&v| (v * 1e6 + 0.5).floor() as i128));
        values.push(sims as i128);
        fake_hash(&values)
    }
}

pub trait Bot: Send + Sync {
    fn act(&mut self, view: &View, chance: &mut dyn Chance) -> (Kind, i64);

    // For a bot that reads the table itself, as obs.rs does for a network: nothing a GameState doesn't tell it
    fn act_at(&mut self, _game: &Match, view: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        self.act(view, chance)
    }

    // Each finished hand at its table, in order, before its next turn: a Python bot's state.previous_hands
    fn learn(&mut self, _record: &HandRecord) {}
}

pub const NAMES: &[&str] = &[
    "bill_chen",
    "call",
    "call_preflop",
    "call_when_big_blind",
    "call_when_blind",
    "default",
    "go_all_in",
    "go_all_in_on_ace",
    "go_all_in_on_pair",
    "phil_hellmuth",
    "raise_by_big_blind_unless_raised",
    "raise_by_half_of_stack",
    "raise_by_pot",
    "raise_by_pot_when_biggest_stack",
    "real_play_statistics",
    "sklansky_and_malmuth",
    "folder",
    "caller",
    "maniac",
    "pusher",
    "wild",
    "shifter",
    "trapper",
    "lean",
    "bayes_reader",
    "ranger",
    "ranger_reads",
    "rulebook",
    "rulebook_reads",
    "hybrid",
    "bully",
    "simple",
    "gto",
    "counter",
    "player_notes",
    "exploiter",
    "alphaholdem",
    "alphaholdem_score",
    "alphaholdem_field",
    "alphaholdem_focus",
    "alphaholdem_sharedenc",
    "alphaholdem_longselfplay",
];

// A new bot by its Python file's name. The pool's bots draw their quirks from the chance, as Python's do when loaded.
pub fn make(name: &str, chance: &mut dyn Chance) -> Option<Box<dyn Bot>> {
    Some(match name {
        "lean" => Box::new(lean::Lean::default()),
        "bayes_reader" => Box::new(bayes::BayesReader::default()),
        "ranger" | "ranger_reads" => Box::new(ranger::Ranger::new(name == "ranger_reads")),
        "rulebook" | "rulebook_reads" => Box::new(rulebook::Rulebook::new(name == "rulebook_reads")),
        "hybrid" => Box::new(ranger::Hybrid::default()),
        "bully" => Box::new(bully::Bully::default()),
        "simple" => Box::new(simple::Simple),
        "gto" => Box::new(gto::Gto::default()),
        "folder" | "caller" | "maniac" | "pusher" => Box::new(simple::Noisy::new(name, chance)),
        "wild" => Box::new(simple::Wild),
        "shifter" => Box::new(simple::Shifter::new(chance)),
        "trapper" => Box::new(simple::Trapper::new(chance)),
        "counter" => Box::new(simple::Counter::new(chance)),
        "player_notes" => Box::new(notes::PlayerNotes::default()),
        "exploiter" => Box::new(notes::Exploiter::default()),
        _ if name.starts_with("alphaholdem") => Box::new(neural::make(name)?),
        _ => Box::new(simple::Example::new(name)?),
    })
}
