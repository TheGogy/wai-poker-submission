pub mod bots;
pub mod eval;
pub mod game;
pub mod net;
pub mod obs;

#[cfg(feature = "python")]
mod python {
    use crate::bots::tracker::Tracker;
    use crate::bots::{self, Bot, Chance, Dice, Fake, View};
    use crate::game::{Blind, HandRecord, Kind, Match as Game, Move, Rng, Rules as GameRules};
    use crate::obs::{self, Showdowns, CARDS_LEN, CARD_PLANES, EXTRA_LEN, FEATS_LEN, FRACTIONS};
    use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyArrayMethods};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use rayon::prelude::*;

    fn random_seed() -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64
    }

    #[pyclass(get_all, set_all, from_py_object)]
    #[derive(Clone)]
    struct Rules {
        hands: u32,
        stack: i64,
        small_blind: i64,
        big_blind: i64,
        blinds_up_every_orbits: u32,
        blinds_up_every_hands: u32,
        blind_levels: Vec<f64>,
        cut_every_orbits: u32,
        cut_every_hands: u32,
        cut_share: f64,
        ante: f64,
        ante_from_orbit: u32,
        ante_from_level: u32,
    }

    #[pymethods]
    impl Rules {
        // The rules from rules.yaml. fastpoker.rules() reads them from poker.internals.rules instead, with any file of changes.
        #[new]
        fn new() -> Self {
            let r = GameRules::default();
            Rules {
                hands: r.hands,
                stack: r.stack,
                small_blind: r.small_blind,
                big_blind: r.big_blind,
                blinds_up_every_orbits: r.blinds_up_every_orbits,
                blinds_up_every_hands: r.blinds_up_every_hands,
                blind_levels: r.blind_levels,
                cut_every_orbits: r.cut_every_orbits,
                cut_every_hands: r.cut_every_hands,
                cut_share: r.cut_share,
                ante: r.ante,
                ante_from_orbit: r.ante_from_orbit,
                ante_from_level: r.ante_from_level,
            }
        }
    }

    impl From<Rules> for GameRules {
        fn from(r: Rules) -> Self {
            GameRules {
                hands: r.hands,
                stack: r.stack,
                small_blind: r.small_blind,
                big_blind: r.big_blind,
                blinds_up_every_orbits: r.blinds_up_every_orbits,
                blinds_up_every_hands: r.blinds_up_every_hands,
                blind_levels: r.blind_levels,
                cut_every_orbits: r.cut_every_orbits,
                cut_every_hands: r.cut_every_hands,
                cut_share: r.cut_share,
                ante: r.ante,
                ante_from_orbit: r.ante_from_orbit,
                ante_from_level: r.ante_from_level,
            }
        }
    }

    fn kind(name: &str) -> PyResult<Kind> {
        // The values of poker.action.Action.Kind
        match name {
            "check" => Ok(Kind::Check),
            "call" => Ok(Kind::Call),
            "raise" => Ok(Kind::Raise),
            "fold" => Ok(Kind::Fold),
            _ => Err(PyValueError::new_err(format!("Expected check, call, raise or fold, but it was {name:?}"))),
        }
    }

    fn kind_name(kind: Kind) -> &'static str {
        match kind {
            Kind::Check => "check",
            Kind::Call => "call",
            Kind::Raise => "raise",
            Kind::Fold => "fold",
        }
    }

    fn blind(blind: Option<Blind>) -> Option<&'static str> {
        blind.map(|blind| if blind == Blind::Small { "small" } else { "big" })
    }

    type PyMove = (usize, usize, &'static str, i64, bool);
    type PyPlayer = (usize, Option<&'static str>, bool, i64, i64);
    type PyRecord = (u32, i64, i64, i64, Vec<PyPlayer>, Vec<u8>, Vec<PyMove>, Vec<(usize, [u8; 2])>, Vec<(usize, i64)>);
    // (this hand's actions, the hands finished since the player's last turn)
    type PyHistory = (Vec<PyMove>, Vec<PyRecord>);

    fn moves(actions: &[Move]) -> Vec<PyMove> {
        actions.iter().map(|&(seat, street, kind, bet, all_in)| (seat, street, kind_name(kind), bet, all_in)).collect()
    }

    // The observation of each game, in one batch, worked out on every core, with the Tracker of the player to act, and
    // with showdowns, each table's, for "extra"
    fn observe_all<'py>(py: Python<'py>, games: &[(&Game, &Tracker)], fractions: &[f64], showdowns: Option<Vec<&Showdowns>>) -> PyResult<Bound<'py, PyDict>> {
        let actions = obs::num_actions(fractions);
        let (mut cards, mut feats, mut mask) = (vec![0u8; games.len() * CARDS_LEN], vec![0.0f32; games.len() * FEATS_LEN], vec![false; games.len() * actions]);
        let mut extra = vec![0.0f32; if showdowns.is_some() { games.len() * EXTRA_LEN } else { 0 }];

        py.detach(|| {
            games.par_iter().zip(cards.par_chunks_mut(CARDS_LEN)).zip(feats.par_chunks_mut(FEATS_LEN)).zip(mask.par_chunks_mut(actions)).for_each(
                |(((&(game, tracker), cards), feats), mask)| obs::observe(game, Some(tracker), fractions, cards, feats, mask),
            );

            if let Some(showdowns) = &showdowns {
                games.par_iter().zip(showdowns).zip(extra.par_chunks_mut(EXTRA_LEN)).for_each(|((&(game, _), showdowns), out)| obs::extra(game, showdowns, None, out));
            }
        });

        let seat: Vec<i64> = games.iter().map(|(game, _)| game.to_act.unwrap() as i64).collect();
        let out = PyDict::new(py);
        out.set_item("cards", cards.into_pyarray(py).reshape([games.len(), CARD_PLANES, 4, 13])?)?;
        out.set_item("feats", feats.into_pyarray(py).reshape([games.len(), FEATS_LEN])?)?;
        out.set_item("mask", mask.into_pyarray(py).reshape([games.len(), actions])?)?;
        out.set_item("seat", seat.into_pyarray(py))?;

        if showdowns.is_some() {
            out.set_item("extra", extra.into_pyarray(py).reshape([games.len(), EXTRA_LEN])?)?;
        }

        Ok(out)
    }

    type SeatedBot = (Box<dyn Bot>, Box<dyn Chance>, usize); // With the records it has learned

    // One table, played a decision at a time. Seats are numbered as in Python's Match, and so are the cards (rank * 4 + suit).
    #[pyclass]
    struct Match {
        game: Game,
        fractions: Vec<f64>,
        bots: Vec<Option<SeatedBot>>, // Rust bots sat at seats, for bot_action
        trackers: Vec<Tracker>, // What each seat without a bot has seen, as policy_net.View's does
        seen: bool,             // Whether the player to act's Tracker has seen this turn
        showdowns: (Showdowns, usize), // For extra, with the records it has learned
    }

    impl Match {
        fn check_to_act(&self) -> PyResult<()> {
            match self.game.to_act {
                Some(_) => Ok(()),
                None => Err(PyRuntimeError::new_err("Nobody is to act, so start the next hand")),
            }
        }

        // Shows the turn to the Tracker of the player to act, once
        fn see(&mut self) {
            let seat = self.game.to_act.unwrap();

            if !self.seen && self.bots[seat].is_none() {
                self.trackers[seat].observe(&View::of(&self.game, seat));
                self.seen = true;
            }
        }

        fn play(&mut self, kind: Kind, amount: i64) -> bool {
            self.see();
            let seat = self.game.to_act.unwrap();

            if self.bots[seat].is_none() {
                self.trackers[seat].acted(kind, amount, &View::of(&self.game, seat));
            }

            self.seen = false;
            self.game.act(kind, amount)
        }
    }

    #[pymethods]
    impl Match {
        #[new]
        #[pyo3(signature = (players, seed=None, rules=None, fractions=FRACTIONS.to_vec()))]
        fn new(players: usize, seed: Option<u64>, rules: Option<Rules>, fractions: Vec<f64>) -> PyResult<Self> {
            if !(2..=64).contains(&players) {
                return Err(PyValueError::new_err(format!("Expected 2 to 64 players, but there were {players}")));
            }

            let rules = rules.map(GameRules::from).unwrap_or_default();
            let mut game = Game::new(players, rules, seed.unwrap_or_else(random_seed));
            game.keep_records = true;
            Ok(Match { game, fractions, bots: (0..players).map(|_| None).collect(), trackers: (0..players).map(|_| Tracker::default()).collect(), seen: false, showdowns: Default::default() })
        }

        // Deals the next hand and plays up to its first decision, from the end of the given deck if there is one
        #[pyo3(signature = (deck=None))]
        fn start_hand(&mut self, deck: Option<Vec<u8>>) -> PyResult<()> {
            if self.game.done() || self.game.to_act.is_some() {
                return Err(PyRuntimeError::new_err("The match is over, or the last hand isn't finished"));
            }

            if let Some(deck) = &deck {
                let mut sorted = deck.clone();
                sorted.sort();

                if sorted != (0..52).collect::<Vec<u8>>() {
                    return Err(PyValueError::new_err("Expected a deck of each card from 0 to 51 once"));
                }
            }

            self.game.start_hand(deck);
            Ok(())
        }

        // An action as in poker.action.Action, by its kind's value. Returns whether it was a mistake, played as a check or fold.
        #[pyo3(signature = (kind, amount=0))]
        fn act(&mut self, kind: &str, amount: i64) -> PyResult<bool> {
            let kind = self::kind(kind)?;
            self.check_to_act()?;
            Ok(self.play(kind, amount))
        }

        // One of the discrete actions in the observation's mask
        fn act_discrete(&mut self, action: usize) -> PyResult<bool> {
            self.check_to_act()?;

            if action >= obs::num_actions(&self.fractions) {
                return Err(PyValueError::new_err(format!("There is no action {action}")));
            }

            let (kind, amount) = obs::to_action(&self.game, &self.fractions, action);
            Ok(self.play(kind, amount))
        }

        // The observation of the player to act, with a batch of one
        fn observe<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            self.check_to_act()?;
            self.see();
            observe_all(py, &[(&self.game, &self.trackers[self.game.to_act.unwrap()])], &self.fractions, None)
        }

        // A VecEnv's "extra" for the player to act, which fastpoker.Reader works out from GameStates
        fn extra(&mut self) -> PyResult<Vec<f32>> {
            self.check_to_act()?;
            let (showdowns, learned) = &mut self.showdowns;

            for record in &self.game.records[*learned..] {
                showdowns.learn(record);
            }

            *learned = self.game.records.len();
            let mut out = vec![0.0; EXTRA_LEN];
            obs::extra(&self.game, showdowns, None, &mut out);
            Ok(out)
        }

        // What poker.GameState holds for a player, which fastpoker.game_state turns into one:
        // ((my seat, hole cards, [(seat, blind, folded, stack, bet) for each player dealt in], pot, board, small blind, big blind, min raise, ante), PyHistory)
        #[allow(clippy::type_complexity)]
        fn state(&self, seat: usize) -> PyResult<((usize, Vec<u8>, Vec<PyPlayer>, i64, Vec<u8>, i64, i64, i64, i64), PyHistory)> {
            let game = &self.game;

            if seat >= game.seats.len() || !game.seats[seat].dealt {
                return Err(PyValueError::new_err(format!("Seat {seat} isn't in this hand")));
            }

            let players = (0..game.seats.len()).filter(|&index| game.seats[index].dealt).map(|index| {
                let other = &game.seats[index];
                (index, blind(other.blind), other.folded, other.stack, other.bet)
            });

            let records = game.records[game.unseen[seat]..].iter().map(|record| {
                let players = record.players.iter().map(|&(index, seat_blind, folded, stack, bet)| (index, blind(seat_blind), folded, stack, bet)).collect();
                (record.number, record.blinds.0, record.blinds.1, record.ante, players, record.board.clone(), moves(&record.actions), record.shown.clone(), record.won.clone())
            });
            let history = (moves(&game.actions), records.collect());

            Ok(((seat, game.seats[seat].hole.to_vec(), players.collect(), game.pot, game.board.clone(), game.small_blind, game.big_blind, game.min_raise, game.ante), history))
        }

        #[getter]
        fn to_act(&self) -> Option<usize> {
            self.game.to_act
        }

        #[getter]
        fn done(&self) -> bool {
            self.game.done()
        }

        #[getter]
        fn button(&self) -> usize {
            self.game.button
        }

        #[setter]
        fn set_button(&mut self, button: usize) -> PyResult<()> {
            if button >= self.game.seats.len() {
                return Err(PyValueError::new_err(format!("There is no seat {button}")));
            }

            self.game.button = button;
            Ok(())
        }

        #[getter]
        fn hand_number(&self) -> u32 {
            self.game.hand_number
        }

        #[getter]
        fn stacks(&self) -> Vec<i64> {
            self.game.seats.iter().map(|seat| seat.stack).collect()
        }

        #[getter]
        fn peaks(&self) -> Vec<i64> {
            self.game.seats.iter().map(|seat| seat.peak).collect()
        }

        #[getter]
        fn errors(&self) -> Vec<u32> {
            self.game.seats.iter().map(|seat| seat.errors).collect()
        }

        #[getter]
        fn hole_cards(&self) -> Vec<Vec<u8>> {
            self.game.seats.iter().map(|seat| if seat.dealt { seat.hole.to_vec() } else { vec![] }).collect()
        }

        // Chips each player won or lost on the last hand to finish
        #[getter]
        fn hand_rewards(&self) -> Vec<i64> {
            self.game.hand_rewards.clone()
        }

        #[getter]
        fn blinds(&self) -> (i64, i64) {
            (self.game.small_blind, self.game.big_blind)
        }

        // Sits one of the Rust bots (fastpoker.BOTS) at a seat for the rest of the match. With fake, its random numbers and
        // equity are the stand-ins tests/test_rust_bots.py gives the Python bots, so the two can be checked action for action.
        #[pyo3(signature = (seat, name, fake=false, seed=0))]
        fn add_bot(&mut self, seat: usize, name: &str, fake: bool, seed: u64) -> PyResult<()> {
            if seat >= self.bots.len() {
                return Err(PyValueError::new_err(format!("There is no seat {seat}")));
            }

            let mut chance: Box<dyn Chance> = if fake { Box::new(Fake::default()) } else { Box::new(Dice(Rng::new(seed))) };
            let bot = bots::make(name, chance.as_mut()).ok_or_else(|| PyValueError::new_err(format!("There is no bot called {name}")))?;
            self.bots[seat] = Some((bot, chance, 0));
            Ok(())
        }

        // What the bot at the seat to act does now, as (kind, amount) for act. It sees the state, as a Python bot would, so
        // ask it once for each of its turns.
        fn bot_action(&mut self) -> PyResult<(&'static str, i64)> {
            self.check_to_act()?;
            let seat = self.game.to_act.unwrap();
            let view = View::of(&self.game, seat);
            let (bot, chance, learned) = self.bots[seat].as_mut().ok_or_else(|| PyValueError::new_err(format!("There is no bot at seat {seat}")))?;

            for record in &self.game.records[*learned..] {
                bot.learn(record);
            }

            *learned = self.game.records.len();
            let (kind, amount) = bot.act_at(&self.game, &view, chance.as_mut());
            Ok((kind_name(kind), amount))
        }
    }

    // alphaholdem.py --reads' "extra" for a bot of the Python engine, which only has GameStates. fastpoker.Reader gives
    // it those, with each player's id as a small number of its own.
    #[pyclass]
    #[derive(Default)]
    struct Reads {
        showdowns: Showdowns,
    }

    fn check_cards(cards: &[u8]) -> PyResult<()> {
        if cards.iter().any(|&card| card >= 52) {
            return Err(PyValueError::new_err("Expected cards from 0 to 51"));
        }

        Ok(())
    }

    #[pymethods]
    impl Reads {
        #[new]
        fn new() -> Self {
            obs::warm(); // Now, rather than in the bot's first turn, which has a second
            Self::default()
        }

        // A finished hand, once: (player, chips put in) for each dealt in, the board in order, each action as (player,
        // street, kind, all in), the cards shown and what was won, by player
        #[allow(clippy::type_complexity)]
        fn learn(&mut self, players: Vec<(usize, i64)>, board: Vec<u8>, actions: Vec<(usize, usize, String, bool)>, shown: Vec<(usize, [u8; 2])>, won: Vec<(usize, i64)>) -> PyResult<()> {
            check_cards(&board)?;
            shown.iter().try_for_each(|(_, cards)| check_cards(cards))?;
            let actions = actions.iter().map(|(player, street, name, all_in)| Ok((*player, *street, kind(name)?, 0, *all_in))).collect::<PyResult<_>>()?;
            let players = players.iter().map(|&(player, put_in)| (player, None, false, 0, put_in)).collect();
            self.showdowns.learn(&HandRecord { number: 0, blinds: (0, 0), ante: 0, players, board, actions, shown, won });
            Ok(())
        }

        // The extra of the player at index me of players: (player, folded, stack, bet) for each dealt in, in seat order.
        // small is the index of the small blind, and hands_at_level counts this hand, of the every a blind level lasts.
        #[allow(clippy::too_many_arguments)]
        fn extra(&self, me: usize, hole: [u8; 2], board: Vec<u8>, players: Vec<(usize, bool, i64, i64)>, pot: i64, small: usize, hands_at_level: u32, every: u32) -> PyResult<Vec<f32>> {
            let n = players.len();
            check_cards(&hole)?;
            check_cards(&board)?;

            if !(2..=64).contains(&n) || me >= n || small >= n || board.len() > 5 {
                return Err(PyValueError::new_err("Expected 2 to 64 players, me and small among them, and at most 5 cards on the board"));
            }

            // The table as obs::extra reads it from a match
            let mut game = Game::new(n, GameRules { blinds_up_every_hands: every, ..Default::default() }, 0);

            for (seat, &(_, folded, stack, bet)) in game.seats.iter_mut().zip(&players) {
                (seat.dealt, seat.folded, seat.stack, seat.bet) = (true, folded, stack, bet);
            }

            let button = if n == 2 { small } else { (small + n - 1) % n };
            game.seats[me].hole = hole;
            game.current_bet = players.iter().map(|player| player.3).max().unwrap();
            game.dealt = (1..=n).map(|offset| (button + offset) % n).collect();
            (game.board, game.pot, game.to_act, game.hands_at_level) = (board, pot, Some(me), hands_at_level);
            let ids: Vec<usize> = players.iter().map(|player| player.0).collect();
            let mut out = vec![0.0; EXTRA_LEN];
            obs::extra(&game, &self.showdowns, Some(&ids), &mut out);
            Ok(out)
        }
    }

    // A network deep/alphaholdem.py --export wrote, for a bot to play without torch
    #[pyclass]
    struct Net(crate::net::Net);

    #[pymethods]
    impl Net {
        #[new]
        fn new(path: std::path::PathBuf) -> PyResult<Self> {
            let text = std::fs::read_to_string(&path).map_err(|error| PyValueError::new_err(format!("{}: {error}", path.display())))?;
            crate::net::Net::parse(&text).map(Net).map_err(PyValueError::new_err)
        }

        // The logits of each action, from policy_net.encode's cards and features, with Reader's extra after them for a
        // --reads network
        fn logits(&self, cards: Vec<usize>, feats: Vec<f32>) -> PyResult<Vec<f32>> {
            if feats.len() < FEATS_LEN || cards.iter().any(|&card| card >= CARDS_LEN) {
                return Err(PyValueError::new_err(format!("Expected at least {FEATS_LEN} features, and cards below {CARDS_LEN}")));
            }

            let mut feats = feats;
            feats.resize(FEATS_LEN + EXTRA_LEN, 0.0);
            Ok(self.0.logits(&cards, &feats))
        }
    }

    // Many tables for training, each with the same number of players, stepped together on every core. Every table plays
    // hand after hand, and a finished match is replaced by a new one straight away, so there is always a decision to make.
    #[pyclass]
    struct VecEnv {
        tables: Vec<Table>,
        players: usize,
        rules: GameRules,
        fractions: Vec<f64>,
        seed: u64,
        setup: Setup,
    }

    // Who sits where at each new match: each seat is a Rust bot (any of names, equally) with chance share, and otherwise
    // decided from Python, by step's actions. Every table has at least one seat decided from Python.
    struct Setup {
        names: Vec<usize>, // Indices in bots::NAMES
        share: f64,
        score: bool, // Rewards are what each hand adds to the competition score, rather than the chips it won
        extra: bool, // Observations have "extra"
    }

    struct Table {
        game: Game,
        index: u64,
        matches: u64, // Matches started at this table, which with its index seeds the next
        owners: Vec<i64>, // Each seat's bot, by its index in bots::NAMES, or -1 for one decided from Python
        bots: Vec<Option<(Box<dyn Bot>, Dice)>>,
        trackers: Vec<Tracker>, // For the seats decided from Python, which see each of their turns once, in settle
        busted: Vec<bool>, // Who went out in the last step
        showdowns: Showdowns,
    }

    impl Table {
        fn new_match(&mut self, players: usize, rules: &GameRules, seed: u64, setup: &Setup) {
            self.matches += 1;
            // Hashed, as splitmix seeds a few apart would share most of their numbers
            let mut rng = Rng::new(Rng::new(seed ^ self.index << 32 ^ self.matches).next_u64());
            self.game = Game::new(players, rules.clone(), rng.next_u64());
            self.game.keep_records = true; // For the bots that learn from them and the showdowns, which take each as it comes
            self.showdowns = Showdowns::default();
            let mut dice = Dice(Rng::new(rng.next_u64()));
            self.owners = (0..players).map(|_| if !setup.names.is_empty() && dice.random() < setup.share { setup.names[rng.below(setup.names.len())] as i64 } else { -1 }).collect();

            if self.owners.iter().all(|&owner| owner >= 0) {
                self.owners[rng.below(players)] = -1;
            }

            self.trackers = (0..players).map(|_| Tracker::default()).collect();
            self.bots = self.owners.iter().map(|&owner| {
                (owner >= 0).then(|| {
                    let mut dice = Dice(Rng::new(rng.next_u64()));
                    (bots::make(bots::NAMES[owner as usize], &mut dice).unwrap(), dice)
                })
            }).collect();
        }

        // Plays on, with the bots' actions, until a seat decided from Python is to act. If the action finished the hand,
        // each player's chips from it go in rewards, in big blinds. Hands after it aren't counted, as nobody decided
        // anything from Python in them before they were over. With Setup.score, rewards are instead what every hand
        // that finished added to each player's competition score (Match.hand_score), as shares of the starting stack, as
        // a seat's decisions are credited across the whole match. A match ends once only bots have chips left.
        #[allow(clippy::too_many_arguments)]
        fn settle(&mut self, players: usize, rules: &GameRules, seed: u64, setup: &Setup, rewards: &mut [f32], hand_done: &mut bool, match_done: &mut bool) {
            loop {
                match self.game.to_act {
                    Some(seat) if self.bots[seat].is_some() => {
                        let view = View::of(&self.game, seat);
                        let (bot, dice) = self.bots[seat].as_mut().unwrap();
                        let (kind, amount) = bot.act_at(&self.game, &view, dice);
                        self.game.act(kind, amount);
                    }
                    Some(seat) => {
                        self.trackers[seat].observe(&View::of(&self.game, seat));
                        return;
                    }
                    None => {
                        if self.game.hand_number > 0 {
                            for record in std::mem::take(&mut self.game.records) {
                                for (bot, _) in self.bots.iter_mut().flatten() {
                                    bot.learn(&record);
                                }

                                if setup.extra {
                                    self.showdowns.learn(&record);
                                }
                            }

                            if setup.score {
                                for (reward, &score) in rewards.iter_mut().zip(&self.game.hand_score) {
                                    *reward += score as f32 / rules.stack as f32;
                                }
                            } else if !*hand_done {
                                for (reward, &chips) in rewards.iter_mut().zip(&self.game.hand_rewards) {
                                    *reward = chips as f32 / self.game.big_blind as f32;
                                }
                            }

                            *hand_done = true;

                            for (busted, &now) in self.busted.iter_mut().zip(&self.game.busted) {
                                *busted |= now;
                            }
                        }

                        let left = (0..players).any(|seat| self.owners[seat] < 0 && self.game.seats[seat].stack > 0);

                        if self.game.done() || !left {
                            *match_done = true;
                            self.new_match(players, rules, seed, setup);
                        }

                        self.game.start_hand(None);
                    }
                }
            }
        }
    }

    #[pymethods]
    impl VecEnv {
        #[new]
        #[pyo3(signature = (envs, players, seed=None, rules=None, fractions=FRACTIONS.to_vec(), bots=Vec::new(), bot_share=0.5, reward="hand", extra=false))]
        #[allow(clippy::too_many_arguments)]
        fn new(envs: usize, players: usize, seed: Option<u64>, rules: Option<Rules>, fractions: Vec<f64>, bots: Vec<String>, bot_share: f64, reward: &str, extra: bool) -> PyResult<Self> {
            if reward != "hand" && reward != "score" {
                return Err(PyValueError::new_err(format!("Expected reward to be hand or score, but it was {reward:?}")));
            }

            if !(2..=obs::MAX_SEATS).contains(&players) {
                return Err(PyValueError::new_err(format!("Expected 2 to {} players, but there were {players}", obs::MAX_SEATS)));
            }

            let names = bot_names(&bots)?;
            let rules = rules.map(GameRules::from).unwrap_or_default();
            let tables = (0..envs as u64).map(|index| Table { game: Game::new(players, rules.clone(), 0), index, matches: 0, owners: Vec::new(), bots: Vec::new(), trackers: Vec::new(), busted: vec![false; players], showdowns: Showdowns::default() }).collect();
            let setup = Setup { names, share: bot_share, score: reward == "score", extra };
            let mut env = VecEnv { tables, players, rules, fractions, seed: seed.unwrap_or_else(random_seed), setup };
            env.reset_games();
            Ok(env)
        }

        // Starts a new match at every table, and returns the first observations
        fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            self.reset_games();
            self.observe(py)
        }

        // Takes one discrete action (an int64 array, one per table) for the player to act at each table. Returns the next
        // observations, the big blinds each seat won or lost in the hand if the action finished it [envs, players], and
        // whether a hand, and a match, finished at each table.
        #[allow(clippy::type_complexity)]
        fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray1<i64>) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>, Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<bool>>)> {
            let actions = actions.as_slice()?;
            let count = obs::num_actions(&self.fractions);
            let n = self.tables.len();

            if actions.len() != n || actions.iter().any(|&action| action < 0 || action as usize >= count) {
                return Err(PyValueError::new_err(format!("Expected an action from 0 to {} for each of the {} tables", count - 1, n)));
            }

            let mut rewards = vec![0.0f32; n * self.players];
            let mut hand_done = vec![false; n];
            let mut match_done = vec![false; n];
            let (players, rules, fractions, seed, setup) = (self.players, &self.rules, &self.fractions, self.seed, &self.setup);

            py.detach(|| {
                self.tables.par_iter_mut().zip(actions).zip(rewards.par_chunks_mut(players)).zip(hand_done.par_iter_mut()).zip(match_done.par_iter_mut()).for_each(
                    |((((table, &action), rewards), hand_done), match_done)| {
                        let (kind, amount) = obs::to_action(&table.game, fractions, action as usize);
                        let seat = table.game.to_act.unwrap();
                        table.trackers[seat].acted(kind, amount, &View::of(&table.game, seat));
                        table.busted.fill(false);
                        table.game.act(kind, amount);
                        table.settle(players, rules, seed, setup, rewards, hand_done, match_done);
                    },
                )
            });

            let rewards = rewards.into_pyarray(py).reshape([n, self.players])?.into_any();
            Ok((self.observe(py)?, rewards, hand_done.into_pyarray(py), match_done.into_pyarray(py)))
        }

        #[getter]
        fn num_actions(&self) -> usize {
            obs::num_actions(&self.fractions)
        }

        // Replaces the bots given, for the matches that start from now on: those under way keep theirs
        #[setter]
        fn set_bots(&mut self, bots: Vec<String>) -> PyResult<()> {
            self.setup.names = bot_names(&bots)?;
            Ok(())
        }

        // Who sits at each seat of each table [envs, players]: a bot, by its index in fastpoker.BOTS, or -1 for a seat
        // decided from Python. It changes when a match ends.
        #[getter]
        fn owners<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let owners: Vec<i64> = self.tables.iter().flat_map(|table| table.owners.iter().copied()).collect();
            Ok(owners.into_pyarray(py).reshape([self.tables.len(), self.players])?.into_any())
        }

        // owners for the players in each slot of the observations' feats [envs, MAX_SEATS], so the player to act first,
        // with -2 for an empty slot
        #[getter]
        fn slot_owners<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let owners: Vec<i64> = self.tables.iter().flat_map(|table| {
                let game = &table.game;
                let mut slots = vec![-2; obs::MAX_SEATS];
                for (slot, seat) in obs::dealt_order(game).enumerate() {
                    slots[slot] = table.owners[seat];
                }
                slots
            }).collect();
            Ok(owners.into_pyarray(py).reshape([self.tables.len(), obs::MAX_SEATS])?.into_any())
        }

        // Who went out at each table [envs, players] in the hands the last step finished, by seat
        #[getter]
        fn busted<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let busted: Vec<bool> = self.tables.iter().flat_map(|table| table.busted.iter().copied()).collect();
            Ok(busted.into_pyarray(py).reshape([self.tables.len(), self.players])?.into_any())
        }

        // Each table's stacks, for scoring a match as it goes
        #[getter]
        fn stacks(&self) -> Vec<Vec<i64>> {
            self.tables.iter().map(|table| table.game.seats.iter().map(|seat| seat.stack).collect()).collect()
        }
    }

    fn bot_names(bots: &[String]) -> PyResult<Vec<usize>> {
        bots.iter()
            .map(|name| bots::NAMES.iter().position(|&n| n == name).ok_or_else(|| PyValueError::new_err(format!("There is no bot called {name}: there are {}", bots::NAMES.join(", ")))))
            .collect()
    }

    impl VecEnv {
        fn reset_games(&mut self) {
            let (players, rules, seed, setup) = (self.players, &self.rules, self.seed, &self.setup);

            self.tables.par_iter_mut().for_each(|table| {
                table.new_match(players, rules, seed, setup);
                let (mut rewards, mut hand, mut done) = (vec![0.0; players], false, false);
                table.settle(players, rules, seed, setup, &mut rewards, &mut hand, &mut done);
            });
        }

        fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let games: Vec<(&Game, &Tracker)> = self.tables.iter().map(|table| (&table.game, &table.trackers[table.game.to_act.unwrap()])).collect();
            observe_all(py, &games, &self.fractions, self.setup.extra.then(|| self.tables.iter().map(|table| &table.showdowns).collect()))
        }
    }

    #[pyfunction]
    fn evaluate(cards: Vec<u8>) -> PyResult<u32> {
        if !(5..=7).contains(&cards.len()) || cards.iter().any(|&card| card >= 52) {
            return Err(PyValueError::new_err("Expected 5 to 7 cards, each from 0 to 51"));
        }

        Ok(crate::eval::evaluate(&cards))
    }

    #[pyfunction]
    fn unpack(score: u32) -> Vec<u32> {
        crate::eval::unpack(score)
    }

    // ranges.monte_carlo in Rust, as the bots use it, less its time budget
    #[pyfunction]
    #[pyo3(signature = (hole, board, centers, aggs, max_sims, hists=None, seed=0))]
    fn monte_carlo(hole: [u8; 2], board: Vec<u8>, centers: Vec<f64>, aggs: Vec<f64>, max_sims: usize, hists: Option<Vec<[f64; 20]>>, seed: u64) -> PyResult<f64> {
        if hole.iter().chain(&board).any(|&card| card >= 52) || board.len() > 5 || aggs.len() < centers.len().min(4) || hists.as_ref().is_some_and(|h| h.len() < centers.len().min(4)) {
            return Err(PyValueError::new_err("Expected cards from 0 to 51, at most 5 on the board, and an agg (and hist) for each center"));
        }

        Ok(bots::ranges::monte_carlo(&mut Rng::new(seed), &hole, &board, &centers, &aggs, max_sims, hists.as_deref()))
    }

    // hands.monte_carlo_equity in Rust, against n_opp random hands, less its time budget
    #[pyfunction]
    #[pyo3(signature = (hole, board, n_opp, samples, seed=0))]
    fn monte_carlo_equity(hole: [u8; 2], board: Vec<u8>, n_opp: usize, samples: usize, seed: u64) -> PyResult<f64> {
        if hole.iter().chain(&board).any(|&card| card >= 52) || board.len() > 5 {
            return Err(PyValueError::new_err("Expected cards from 0 to 51, and at most 5 on the board"));
        }

        Ok(bots::hands::monte_carlo_equity(&mut Rng::new(seed), &hole, &board, n_opp, samples))
    }

    // examples/exploiter.py's equity in Rust, against a hand from the top share of starting hands for each width
    #[pyfunction]
    #[pyo3(signature = (hole, board, widths, sims, seed=0))]
    fn ranked_equity(hole: [u8; 2], board: Vec<u8>, widths: Vec<f64>, sims: usize, seed: u64) -> PyResult<f64> {
        if hole.iter().chain(&board).any(|&card| card >= 52) || board.len() > 5 || widths.is_empty() {
            return Err(PyValueError::new_err("Expected cards from 0 to 51, at most 5 on the board, and a width for each opponent"));
        }

        Ok(bots::notes::ranked_equity(&mut Rng::new(seed), &hole, &board, &widths, sims))
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<Rules>()?;
        m.add_class::<Match>()?;
        m.add_class::<VecEnv>()?;
        m.add_class::<Reads>()?;
        m.add_class::<Net>()?;
        m.add_function(wrap_pyfunction!(evaluate, m)?)?;
        m.add_function(wrap_pyfunction!(unpack, m)?)?;
        m.add_function(wrap_pyfunction!(monte_carlo, m)?)?;
        m.add_function(wrap_pyfunction!(monte_carlo_equity, m)?)?;
        m.add_function(wrap_pyfunction!(ranked_equity, m)?)?;
        m.add("CARD_PLANES", CARD_PLANES)?;
        m.add("FEATS_LEN", FEATS_LEN)?;
        m.add("OPP_FEATS", obs::OPP_FEATS)?;
        m.add("MAX_SEATS", obs::MAX_SEATS)?;
        m.add("HAND_FEATS", obs::HAND_FEATS)?;
        m.add("SHOWN_FEATS", obs::SHOWN_FEATS)?;
        m.add("FRACTIONS", FRACTIONS.to_vec())?;
        m.add("BOTS", bots::NAMES.to_vec())?;
        Ok(())
    }
}
