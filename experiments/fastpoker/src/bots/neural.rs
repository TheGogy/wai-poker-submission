// distilled/alphaholdem*.py: the small networks deep/alphaholdem.py distilled, each from the weights file its Python bot
// loads (common/<name>_weights.py, built in). They see the table as obs.rs gives it, which policy_net.encode matches.

use super::tracker::Tracker;
use super::{Bot, Chance, View};
use crate::game::{Kind, Match};
use crate::net::Net;
use crate::obs::{self, CARDS_LEN, FEATS_LEN, FRACTIONS};
use std::sync::LazyLock;

macro_rules! nets {
    ($($name:literal: $weights:literal),*) => {
        [$(($name, LazyLock::new(|| Net::parse(include_str!(concat!("../../../common/", $weights, "_weights.py"))).unwrap()))),*]
    };
}

static NETS: [(&str, LazyLock<Net>); 6] = nets!(
    "alphaholdem": "alphaholdem", "alphaholdem_score": "alphaholdem_score", "alphaholdem_field": "alphaholdem_field", "alphaholdem_focus": "alphaholdem_focus",
    "alphaholdem_sharedenc": "alphaholdem_sharedencoder", "alphaholdem_longselfplay": "alphaholdem_longselfplay"
);

pub struct Distilled {
    net: &'static Net,
    tracker: Tracker,
}

pub fn make(name: &str) -> Option<Distilled> {
    let (_, net) = NETS.iter().find(|(bot, _)| *bot == name)?;
    Some(Distilled { net, tracker: Tracker::default() })
}

impl Bot for Distilled {
    fn act(&mut self, _: &View, _: &mut dyn Chance) -> (Kind, i64) {
        unimplemented!("A network's inputs are worked out from the table, so it plays through act_at")
    }

    // policy_net.choose
    fn act_at(&mut self, game: &Match, view: &View, chance: &mut dyn Chance) -> (Kind, i64) {
        self.tracker.observe(view);
        let (mut cards, mut feats, mut mask) = ([0u8; CARDS_LEN], [0.0f32; FEATS_LEN], [false; FRACTIONS.len() + 3]);
        obs::observe(game, Some(&self.tracker), &FRACTIONS, &mut cards, &mut feats, &mut mask);
        let ones: Vec<usize> = (0..CARDS_LEN).filter(|&index| cards[index] == 1).collect();
        let logits = self.net.logits(&ones, &feats);

        // Python's random.choices, by the odds of each action the mask allows
        let top = logits.iter().zip(mask).filter(|&(_, ok)| ok).map(|(&logit, _)| logit as f64).fold(f64::MIN, f64::max);
        let mut total = 0.0;
        let sums: Vec<f64> = logits.iter().zip(mask).map(|(&logit, ok)| {
            total += if ok { (logit as f64 - top).exp() } else { 0.0 };
            total
        }).collect();
        let at = chance.random() * total;
        let action = sums.iter().position(|&sum| sum > at).unwrap_or(sums.len() - 1).min(sums.len() - 1);

        let (kind, amount) = obs::to_action(game, &FRACTIONS, action);
        let kind = if kind == Kind::Call && view.to_call() == 0 { Kind::Check } else { kind }; // As policy_net.to_action
        self.tracker.acted(kind, amount, view);
        (kind, amount)
    }
}
