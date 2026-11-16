// poker/internals/engine.py's Match, turned inside out: instead of asking each AI for an action, it stops at every decision
// (`to_act`) and waits for `act`. Everything else is the same, down to the rounding, so that the same cards and actions
// give the same chips. Only the frames for the visualiser, the time limit and the tournament's tables are left out.

use crate::eval::evaluate;

pub const BONUS_CHIPS: i64 = 10; // As poker/internals/tournament.py's

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Check,
    Call,
    Raise,
    Fold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blind {
    Small,
    Big,
}

// The same as rules.yaml. Anything left at 0 is off, as there.
#[derive(Clone, Debug, PartialEq)]
pub struct Rules {
    pub hands: u32,
    pub stack: i64,
    pub small_blind: i64,
    pub big_blind: i64,
    pub blinds_up_every_orbits: u32,
    pub blinds_up_every_hands: u32,
    pub blind_levels: Vec<f64>,
    pub cut_every_orbits: u32,
    pub cut_every_hands: u32,
    pub cut_share: f64,
    pub ante: f64,
    pub ante_from_orbit: u32,
    pub ante_from_level: u32,
}

impl Default for Rules {
    fn default() -> Self {
        // Kept the same as poker/internals/rules.yaml, which the Python tests check
        Rules {
            hands: 0,
            stack: 200,
            small_blind: 1,
            big_blind: 2,
            blinds_up_every_orbits: 0,
            blinds_up_every_hands: 15,
            blind_levels: vec![1.0, 2.0, 3.0, 5.0],
            cut_every_orbits: 0,
            cut_every_hands: 0,
            cut_share: 0.25,
            ante: 0.25,
            ante_from_orbit: 0,
            ante_from_level: 4,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Seat {
    pub stack: i64,
    pub hole: [u8; 2],
    pub blind: Option<Blind>,
    pub dealt: bool,
    pub folded: bool,
    pub bet: i64,       // Chips put in during the current betting round
    pub total_bet: i64, // Chips put in during the current hand
    pub errors: u32,
    pub peak: i64,
    pub street_bets: [i64; 4], // What `bet` was at the end of each betting round of this hand, for the observations
}

// Something a player chose to do in a hand: (seat, street, what they did, their bet on the street after it, whether it put them all in)
pub type Move = (usize, usize, Kind, i64, bool);

// A finished hand, as poker.game_state.HandRecord has it, by seat
#[derive(Clone, Debug)]
pub struct HandRecord {
    pub number: u32,
    pub blinds: (i64, i64),
    pub ante: i64,
    pub players: Vec<(usize, Option<Blind>, bool, i64, i64)>, // (seat, blind, folded, stack after the hand, chips put in during it) for each dealt in
    pub board: Vec<u8>,
    pub actions: Vec<Move>,
    pub shown: Vec<(usize, [u8; 2])>, // In the order they showed
    pub won: Vec<(usize, i64)>,
}

// splitmix64, which is plenty for shuffling
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[derive(Clone, Debug)]
pub struct Match {
    pub rules: Rules,
    pub seats: Vec<Seat>,
    pub small_blind: i64,
    pub big_blind: i64,
    pub blind_level: usize,
    pub hands_at_level: u32,
    pub hands_since_cut: u32,
    pub orbits_completed: u32,
    pub orbits_at_level: u32,
    pub orbits_since_cut: u32,
    buttons_this_orbit: u64, // A bit for each seat
    pub ante: i64,
    pub button: usize,
    pub hand_number: u32, // Hands started so far
    rng: Rng,
    deck: Vec<u8>,
    pub board: Vec<u8>,
    pub pot: i64,
    pub current_bet: i64,
    pub min_raise: i64,
    pub street: usize, // 0 preflop to 3 river
    pub dealt: Vec<usize>, // The players in this hand, in the order they act after the flop, ending with the button
    order: Vec<usize>,
    acted: u64,
    index: usize,
    skipped: usize,
    pub to_act: Option<usize>, // None between hands
    pub hand_start: Vec<i64>,  // Stacks at the start of the hand, after any cut
    pub hand_rewards: Vec<i64>, // Chips each player won or lost on the last hand to finish
    pub hand_score: Vec<i64>,   // What the last hand added to each player's competition score (see settle)
    pub busted: Vec<bool>,      // Who went out on the last hand
    pub seen_peak: Vec<i64>,    // The most chips each player has started a hand with, as seen at its first turn in it
    decided: u64,               // Players who have had a turn this hand
    total_chips: i64,
    pub actions: Vec<Move>,     // This hand's
    aggressor: Option<usize>,   // The last to bet or raise in this betting round
    won: Vec<i64>,              // What each player has won from the pot this hand
    pub shown: Vec<usize>,      // Who showed their cards at the last showdown, in the order they did (see settle)
    pub keep_records: bool,     // Whether to keep a HandRecord of every hand, which only a Python bot's GameState needs
    pub records: Vec<HandRecord>,
    pub unseen: Vec<usize>,     // The first record each player hasn't had a turn since
}

impl Match {
    pub fn new(players: usize, rules: Rules, seed: u64) -> Self {
        assert!((2..=64).contains(&players), "Expected 2 to 64 players, but there were {players}");
        let mut rng = Rng::new(seed);
        let button = rng.below(players);
        let seats = vec![Seat { stack: rules.stack, peak: rules.stack, ..Seat::default() }; players];

        Match {
            small_blind: rules.small_blind,
            big_blind: rules.big_blind,
            min_raise: rules.big_blind,
            rules,
            seats,
            blind_level: 0,
            hands_at_level: 0,
            hands_since_cut: 0,
            orbits_completed: 0,
            orbits_at_level: 0,
            orbits_since_cut: 0,
            buttons_this_orbit: 0,
            ante: 0,
            button,
            hand_number: 0,
            rng,
            deck: Vec::new(),
            board: Vec::new(),
            pot: 0,
            current_bet: 0,
            street: 0,
            dealt: Vec::new(),
            order: Vec::new(),
            acted: 0,
            index: 0,
            skipped: 0,
            to_act: None,
            hand_start: vec![0; players],
            hand_rewards: vec![0; players],
            hand_score: vec![0; players],
            busted: vec![false; players],
            seen_peak: vec![0; players],
            decided: 0,
            total_chips: 0,
            actions: Vec::new(),
            aggressor: None,
            won: vec![0; players],
            shown: Vec::new(),
            keep_records: false,
            records: Vec::new(),
            unseen: vec![0; players],
        }
    }

    pub fn is_over(&self) -> bool {
        self.seats.iter().filter(|seat| seat.stack > 0).count() < 2
    }

    // Whether Python's Match.play would stop here
    pub fn done(&self) -> bool {
        self.to_act.is_none() && (self.is_over() || (self.rules.hands > 0 && self.hand_number >= self.rules.hands))
    }

    pub fn current_ante(&self) -> i64 {
        let rules = &self.rules;
        let started = (rules.ante_from_level > 0 && self.blind_level as u32 + 1 >= rules.ante_from_level)
            || (rules.ante_from_orbit > 0 && self.orbits_completed + 1 >= rules.ante_from_orbit)
            || (rules.ante_from_level == 0 && rules.ante_from_orbit == 0);

        if rules.ante > 0.0 && started {
            (rules.ante * self.big_blind as f64 / rules.big_blind as f64 + 0.5) as i64
        } else {
            0
        }
    }

    fn blinds_due(&self) -> bool {
        let rules = &self.rules;
        (rules.blinds_up_every_orbits > 0 && rules.blinds_up_every_orbits <= self.orbits_at_level)
            || (rules.blinds_up_every_hands > 0 && rules.blinds_up_every_hands <= self.hands_at_level)
    }

    fn raise_blinds(&mut self) {
        let levels = &self.rules.blind_levels;
        self.blind_level += 1;
        self.hands_at_level = 0;
        self.orbits_at_level = 0;
        let scale = levels[self.blind_level % levels.len()] / levels[0] * 10f64.powi((self.blind_level / levels.len()) as i32);
        self.small_blind = (self.rules.small_blind as f64 * scale + 0.5) as i64;
        self.big_blind = (self.rules.big_blind as f64 * scale + 0.5) as i64;
    }

    // The players in this hand, in the order they act, starting from the given seat
    fn dealt_from(&self, start: usize) -> Vec<usize> {
        let n = self.seats.len();
        (start..start + n).map(|index| index % n).filter(|&index| self.seats[index].dealt).collect()
    }

    pub fn live(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.seats.len()).filter(|&index| self.seats[index].dealt && !self.seats[index].folded)
    }

    fn put_in(&mut self, index: usize, amount: i64) -> i64 {
        let seat = &mut self.seats[index];
        let amount = amount.min(seat.stack);
        seat.stack -= amount;
        seat.bet += amount;
        seat.total_bet += amount;
        self.pot += amount;
        amount
    }

    // Deals the next hand and plays up to its first decision. `deck` is a shuffled deck to deal from the end of, as Python's
    // deck.pop() does, and otherwise the match shuffles its own.
    pub fn start_hand(&mut self, deck: Option<Vec<u8>>) {
        assert!(!self.done(), "The match is over");
        assert!(self.to_act.is_none(), "The last hand isn't finished");
        let rules = &self.rules;

        if (rules.cut_every_orbits > 0 && rules.cut_every_orbits <= self.orbits_since_cut)
            || (rules.cut_every_hands > 0 && rules.cut_every_hands <= self.hands_since_cut)
        {
            self.hands_since_cut = 0;
            self.orbits_since_cut = 0;
            let share = rules.cut_share;

            for seat in &mut self.seats {
                seat.stack -= (seat.stack as f64 * share) as i64; // Rounded down, so that nobody is put out by it
            }
        }

        if self.blinds_due() {
            self.raise_blinds();
        }

        self.hands_at_level += 1;
        self.hands_since_cut += 1;
        self.hand_number += 1;
        self.ante = self.current_ante();
        self.total_chips = self.seats.iter().map(|seat| seat.stack).sum();

        for seat in &mut self.seats {
            *seat = Seat { stack: seat.stack, dealt: seat.stack > 0, errors: seat.errors, peak: seat.peak, ..Seat::default() };
        }

        self.hand_start = self.seats.iter().map(|seat| seat.stack).collect();
        self.decided = 0;
        self.button = self.dealt_from(self.button + 1)[0];
        self.dealt = self.dealt_from(self.button + 1);

        self.deck = deck.unwrap_or_else(|| {
            let mut deck: Vec<u8> = (0..52).collect();

            for index in (1..deck.len()).rev() {
                deck.swap(index, self.rng.below(index + 1));
            }

            deck
        });

        for &index in &self.dealt {
            self.seats[index].hole = [self.deck.pop().unwrap(), self.deck.pop().unwrap()];
        }

        self.board.clear();
        self.pot = 0;
        self.current_bet = 0;
        self.min_raise = self.big_blind;
        self.street = 0;
        self.actions.clear();
        self.aggressor = None;
        self.won.fill(0);

        let (small, big) = if self.dealt.len() == 2 { (self.dealt[1], self.dealt[0]) } else { (self.dealt[0], self.dealt[1]) };
        self.seats[small].blind = Some(Blind::Small);
        self.seats[big].blind = Some(Blind::Big);

        if self.ante > 0 {
            // An ante goes straight into the pot, and doesn't count towards calling a bet
            for index in self.dealt.clone() {
                self.put_in(index, self.ante);
                self.seats[index].bet = 0;
            }
        }

        self.put_in(small, self.small_blind);
        self.put_in(big, self.big_blind);
        self.current_bet = self.seats[small].bet.max(self.seats[big].bet);

        self.order = self.dealt_from(big + 1);
        self.acted = 0;
        self.index = 0;
        self.skipped = 0;
        self.advance();
    }

    fn must_act(&self, index: usize) -> bool {
        let seat = &self.seats[index];

        if seat.folded || seat.stack == 0 || self.live().count() < 2 {
            return false;
        }

        if seat.bet < self.current_bet {
            return true;
        }

        if self.acted >> index & 1 == 1 {
            return false;
        }

        self.live().filter(|&other| self.seats[other].stack > 0).count() > 1 // Otherwise there is nobody left to bet against
    }

    // Plays on until someone has to act, or the hand is over
    fn advance(&mut self) {
        loop {
            while self.skipped < self.order.len() {
                let index = self.order[self.index % self.order.len()];
                self.index += 1;

                if self.must_act(index) {
                    self.to_act = Some(index);

                    if self.decided >> index & 1 == 0 {
                        // What a bot sees of its peak: its chips when the hand began, at its first turn in it
                        self.decided |= 1 << index;
                        let seat = &self.seats[index];
                        self.seen_peak[index] = self.seen_peak[index].max(seat.stack + seat.bet + self.ante);
                    }

                    return;
                }

                self.skipped += 1;
            }

            self.return_uncalled();

            for &index in &self.dealt {
                let seat = &mut self.seats[index];
                seat.street_bets[self.street] = seat.bet;
            }

            if self.street == 3 || self.live().count() < 2 {
                self.to_act = None;
                self.settle();
                return;
            }

            for &index in &self.dealt {
                self.seats[index].bet = 0;
            }

            self.street += 1;
            self.current_bet = 0;
            self.min_raise = self.big_blind;
            self.aggressor = None;

            for _ in 0..if self.street == 1 { 3 } else { 1 } {
                let card = self.deck.pop().unwrap();
                self.board.push(card);
            }

            self.order = self.dealt.clone();
            self.acted = 0;
            self.index = 0;
            self.skipped = 0;
        }
    }

    // Whether the player to act may raise, and the most they can raise by
    pub fn raise_room(&self) -> (bool, i64) {
        let index = self.to_act.expect("Nobody is to act");
        let most = self.seats[index].stack - (self.current_bet - self.seats[index].bet);
        let can_be_called = self.live().any(|other| other != index && self.seats[other].stack > 0);
        (most > 0 && can_be_called, most)
    }

    // What a raise by `amount` becomes, once it is kept between the smallest raise and all in
    pub fn raise_by(&self, amount: i64) -> i64 {
        let (_, most) = self.raise_room();
        if most < self.min_raise { most } else { amount.min(most).max(self.min_raise) }
    }

    // The action of the player to act. A check with a bet to call, or a raise by less than a chip, is a mistake which is
    // played as a check or a fold, as when a Python AI goes wrong. Returns whether it was a mistake.
    pub fn act(&mut self, kind: Kind, amount: i64) -> bool {
        let index = self.to_act.expect("Nobody is to act");
        let to_call = self.current_bet - self.seats[index].bet;
        let mistake = (kind == Kind::Check && to_call > 0) || (kind == Kind::Raise && amount <= 0);
        let mut kind = kind;

        if mistake {
            self.seats[index].errors += 1;
            kind = if to_call == 0 { Kind::Check } else { Kind::Fold };
        }

        if kind == Kind::Raise && !self.raise_room().0 {
            kind = Kind::Call;
        }

        if kind == Kind::Call && to_call == 0 {
            kind = Kind::Check;
        }

        match kind {
            Kind::Fold => self.seats[index].folded = true,
            Kind::Check => {}
            Kind::Call => {
                self.put_in(index, to_call);
            }
            Kind::Raise => {
                let amount = self.raise_by(amount);
                self.put_in(index, to_call + amount);
                self.current_bet = self.seats[index].bet;
                self.min_raise = self.min_raise.max(amount);
                self.aggressor = Some(index);
            }
        }

        let seat = &self.seats[index];
        self.actions.push((index, self.street, kind, seat.bet, seat.stack == 0 && matches!(kind, Kind::Call | Kind::Raise)));
        self.unseen[index] = self.records.len();

        self.acted |= 1 << index;
        self.skipped = 0;
        self.advance();
        mistake
    }

    // If nobody matched the biggest bet, the unmatched part goes back
    fn return_uncalled(&mut self) {
        let dealt: Vec<usize> = (0..self.seats.len()).filter(|&index| self.seats[index].dealt).collect();
        let top = dealt.iter().copied().reduce(|best, index| if self.seats[index].total_bet > self.seats[best].total_bet { index } else { best }).unwrap();
        let next = dealt.iter().filter(|&&index| index != top).map(|&index| self.seats[index].total_bet).max().unwrap();
        let seat = &mut self.seats[top];
        let excess = seat.total_bet - next;

        if excess > 0 && !seat.folded {
            seat.stack += excess;
            seat.bet -= excess.min(seat.bet); // Any more than their bet is part of their ante
            seat.total_bet -= excess;
            self.pot -= excess;
        }
    }

    fn award(&mut self, winners: &[usize], amount: i64) {
        let (share, extra) = (amount / winners.len() as i64, amount % winners.len() as i64);

        for (place, &index) in winners.iter().enumerate() {
            self.seats[index].stack += share + ((place as i64) < extra) as i64;
            self.won[index] += share + ((place as i64) < extra) as i64;
        }

        self.pot -= amount;
    }

    // The main pot and side pots, each with the players who can win it
    fn pots(&self) -> Vec<(i64, Vec<usize>)> {
        let mut levels: Vec<i64> = self.dealt.iter().map(|&index| self.seats[index].total_bet).filter(|&bet| bet > 0).collect();
        levels.sort();
        levels.dedup();
        let mut pots: Vec<(i64, Vec<usize>)> = Vec::new();
        let mut previous = 0;

        for level in levels {
            let amount = self.dealt.iter().map(|&index| self.seats[index].total_bet.min(level) - self.seats[index].total_bet.min(previous)).sum();
            let eligible: Vec<usize> = self.dealt.iter().copied().filter(|&index| !self.seats[index].folded && self.seats[index].total_bet >= level).collect();
            previous = level;

            match pots.last_mut() {
                Some(last) if eligible.is_empty() || eligible == last.1 => last.0 += amount,
                _ => pots.push((amount, eligible)),
            }
        }

        pots
    }

    fn settle(&mut self) {
        let live: Vec<usize> = self.live().collect();
        self.shown.clear();

        for &index in &self.dealt {
            self.seats[index].bet = 0;
        }

        if live.len() == 1 {
            self.award(&live, self.pot);
        } else {
            let mut scores = vec![0; self.seats.len()];

            for &index in &live {
                let seat = &self.seats[index];
                scores[index] = evaluate(&[&seat.hole[..], &self.board].concat());
            }

            let order: Vec<usize> = self.dealt.iter().copied().filter(|&index| !self.seats[index].folded).collect();

            if order.iter().any(|&index| self.seats[index].stack == 0) {
                self.shown = order; // Once anyone is all in, every hand is shown
            } else {
                // The river's last bettor or raiser shows first, then round the table whoever can beat or tie the best hand shown so far
                let start = self.aggressor.and_then(|aggressor| order.iter().position(|&index| index == aggressor)).unwrap_or(0);
                let mut best = 0;

                for step in 0..order.len() {
                    let index = order[(start + step) % order.len()];

                    if self.shown.is_empty() || scores[index] >= best {
                        self.shown.push(index);
                        best = scores[index];
                    }
                }
            }

            for (amount, eligible) in self.pots() {
                let best = eligible.iter().map(|&index| scores[index]).max().unwrap();
                let winners: Vec<usize> = eligible.into_iter().filter(|&index| scores[index] == best).collect(); // Any odd chips go to the first players after the button
                self.award(&winners, amount);
            }
        }

        if self.keep_records {
            let dealt = (0..self.seats.len()).filter(|&index| self.seats[index].dealt);
            self.records.push(HandRecord {
                number: self.hand_number,
                blinds: (self.small_blind, self.big_blind),
                ante: self.ante,
                players: dealt.map(|index| { let seat = &self.seats[index]; (index, seat.blind, seat.folded, seat.stack, seat.total_bet) }).collect(),
                board: self.board.clone(),
                actions: self.actions.clone(),
                shown: self.shown.iter().map(|&index| (index, self.seats[index].hole)).collect(),
                won: (0..self.seats.len()).filter(|&index| self.won[index] > 0).map(|index| (index, self.won[index])).collect(),
            });
        }

        for index in 0..self.seats.len() {
            let seat = &mut self.seats[index];
            self.hand_rewards[index] = seat.stack - self.hand_start[index];
            self.busted[index] = seat.dealt && seat.stack == 0;
            self.hand_score[index] = seat.peak.max(seat.stack) - seat.peak;

            if seat.dealt {
                seat.peak = seat.peak.max(seat.stack);
                seat.dealt = seat.stack > 0;
            }
        }

        // The competition's score is a player's peak chips plus BONUS_CHIPS for each place above last, so each player
        // still in gains BONUS_CHIPS for every other player who goes out. Of those who go out on the same hand, the one who
        // began it with more chips (then the earlier seat) places higher, as tournament.py has it. Added up over a match,
        // a player's hand_score is their score less the starting stack and one BONUS_CHIPS.
        let beats = |a: usize, b: usize| self.hand_start[a] > self.hand_start[b] || (self.hand_start[a] == self.hand_start[b] && a < b);

        for index in 0..self.seats.len() {
            let passed = (0..self.seats.len()).filter(|&other| self.busted[other] && (self.seats[index].stack > 0 || (self.busted[index] && beats(index, other))));
            self.hand_score[index] += BONUS_CHIPS * passed.count() as i64;
        }

        assert!(self.pot == 0 && self.seats.iter().map(|seat| seat.stack).sum::<i64>() == self.total_chips, "Chips were created or destroyed");
        self.buttons_this_orbit |= 1 << self.button;

        if (0..self.seats.len()).all(|index| self.seats[index].stack == 0 || self.buttons_this_orbit >> index & 1 == 1) {
            self.orbits_completed += 1;
            self.orbits_at_level += 1;
            self.orbits_since_cut += 1;
            self.buttons_this_orbit = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chips_are_kept_over_many_matches() {
        // Random actions, which finish every match and hit the assert on the chips in settle
        let mut rng = Rng::new(1);

        for seed in 0..200 {
            let mut game = Match::new(2 + seed as usize % 7, Rules::default(), seed);

            while !game.done() {
                game.start_hand(None);

                while game.to_act.is_some() {
                    let kind = [Kind::Check, Kind::Call, Kind::Raise, Kind::Fold][rng.below(4)];
                    game.act(kind, rng.below(60) as i64);
                }
            }

            assert_eq!(game.seats.iter().map(|seat| seat.stack).sum::<i64>(), game.rules.stack * game.seats.len() as i64);
        }
    }

    #[test]
    fn hand_scores_add_up_to_the_score() {
        // tournament.py's score for one table: peak + BONUS_CHIPS * (players + 1 - place), where those who go out on
        // the same hand are placed by the chips they began it with, then by seat
        let mut rng = Rng::new(2);

        for seed in 0..100 {
            let n = 2 + seed as usize % 7;
            let mut game = Match::new(n, Rules::default(), seed);
            let (mut total, mut place, mut places) = (vec![0; n], n, vec![1; n]);

            while !game.done() {
                game.start_hand(None);

                while game.to_act.is_some() {
                    let kind = [Kind::Check, Kind::Call, Kind::Raise, Kind::Fold][rng.below(4)];
                    game.act(kind, rng.below(60) as i64);
                }

                let mut out: Vec<usize> = (0..n).filter(|&index| game.busted[index]).collect();
                out.sort_by_key(|&index| (std::cmp::Reverse(game.hand_start[index]), index));
                for (rank, &index) in out.iter().enumerate() {
                    places[index] = place - out.len() + 1 + rank;
                }
                for index in 0..n {
                    total[index] += game.hand_score[index];
                }
                place -= out.len();
            }

            for index in 0..n {
                let score = game.seats[index].peak + BONUS_CHIPS * (n + 1 - places[index]) as i64;
                assert_eq!(total[index], score - game.rules.stack - BONUS_CHIPS, "seed {seed}, seat {index}");
            }
        }
    }
}
