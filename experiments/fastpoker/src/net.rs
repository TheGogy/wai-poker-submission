// A network trained by deep/alphaholdem.py, played without torch: Net and BigNet's forward, with --opp and --reads, from
// the file its --export writes (each tensor a line: 'name': ([shape], 'base64 of little-endian float32')).
// tests/test_alphaholdem.py checks the logits are torch's.

use crate::obs::{FEATS_LEN, GLOBAL_FEATS, HAND_FEATS, MAX_SEATS, OPP_FEATS, SEAT_FEATS, SHOWN_FEATS};
use std::collections::HashMap;

struct Tensor {
    cols: usize, // Of a matrix's rows, or the length of a vector
    data: Vec<f32>,
}

pub struct Net(HashMap<String, Tensor>);

fn base64(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0);

    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue, // The padding
        };
        acc = acc << 6 | value as u32;
        bits += 6;

        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }

    out
}

// In 8 sums, which the compiler can turn into vector instructions, as it can't one sum of floats
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8));
    let tail: f32 = a.remainder().iter().zip(b.remainder()).map(|(x, y)| x * y).sum();
    let mut sums = [0.0f32; 8];

    for (x, y) in a.zip(b) {
        for lane in 0..8 {
            sums[lane] += x[lane] * y[lane];
        }
    }

    sums.iter().sum::<f32>() + tail
}

impl Net {
    pub fn parse(text: &str) -> Result<Net, String> {
        let mut tensors = HashMap::new();

        for line in text.lines().filter(|line| line.trim_start().starts_with('\'')) {
            let parts: Vec<&str> = line.split('\'').collect();

            if parts.len() < 4 {
                return Err(format!("Expected 'name': ([shape], 'data'), but the line was {:?}", &line[..line.len().min(60)]));
            }

            let cols = parts[2].split(|c: char| !c.is_ascii_digit()).filter_map(|number| number.parse().ok()).next_back().unwrap_or(1);
            let data = base64(parts[3]).chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect();
            tensors.insert(parts[1].to_string(), Tensor { cols, data });
        }

        let net = Net(tensors);
        let layers = ["cards", "feats", "policy"].into_iter().chain(if net.0.contains_key("blocks.0.fc1.weight") { vec!["norm"] } else { vec!["trunk1", "trunk2"] });

        match layers.flat_map(|layer| [format!("{layer}.weight"), format!("{layer}.bias")]).find(|name| !net.0.contains_key(name)) {
            Some(missing) => Err(format!("These aren't a network's weights: there is no {missing}")),
            None => Ok(net),
        }
    }

    // A layer on the first of x that its weights have columns for, so a network trained on fewer features reads those
    fn dense(&self, layer: &str, x: &[f32], relu: bool) -> Vec<f32> {
        let (weight, bias) = (&self.0[&format!("{layer}.weight")], &self.0[&format!("{layer}.bias")]);
        weight.data.chunks_exact(weight.cols).zip(&bias.data).map(|(row, bias)| {
            let out = dot(row, x) + bias;
            if relu { out.max(0.0) } else { out }
        }).collect()
    }

    fn norm(&self, layer: &str, x: &[f32]) -> Vec<f32> {
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let deviation = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
        let (weight, bias) = (&self.0[&format!("{layer}.weight")], &self.0[&format!("{layer}.bias")]);
        x.iter().zip(&weight.data).zip(&bias.data).map(|((v, weight), bias)| (v - mean) / deviation * weight + bias).collect()
    }

    // The policy's logits, from the indices of the cards input which are 1 and the features (with "extra" after them
    // for a --reads network)
    pub fn logits(&self, cards: &[usize], feats: &[f32]) -> Vec<f32> {
        let logs: Vec<f32> = feats.iter().map(|x| x.ln_1p()).collect();
        let (weight, bias) = (&self.0["cards.weight"], &self.0["cards.bias"]);
        let mut x: Vec<f32> = bias.data.iter().enumerate().map(|(row, bias)| (bias + cards.iter().map(|card| weight.data[row * weight.cols + card]).sum::<f32>()).max(0.0)).collect();
        let hud = MAX_SEATS * SEAT_FEATS + GLOBAL_FEATS;

        if let Some(fc1) = self.0.get("opp.fc1.weight") {
            // As alphaholdem.Opponents: our own features, then one encoder for each other player, summed and maxed
            let reads = fc1.cols > SEAT_FEATS + OPP_FEATS + 2 * (MAX_SEATS - 1);
            let mut hero = [&logs[..SEAT_FEATS], &logs[MAX_SEATS * SEAT_FEATS..hud + OPP_FEATS]].concat();

            if reads {
                hero.extend(&logs[FEATS_LEN..FEATS_LEN + HAND_FEATS + SHOWN_FEATS]);
            }

            x.extend(self.dense("feats", &hero, true));
            let players = (feats[MAX_SEATS * SEAT_FEATS + 8] * MAX_SEATS as f32).round() as usize;
            let width = self.0["opp.fc2.bias"].data.len();
            let (mut sum, mut most) = (vec![0.0f32; width], vec![0.0f32; width]);

            for slot in (1..MAX_SEATS).filter(|slot| feats[slot * SEAT_FEATS] != 0.0) {
                let mut input = [&logs[slot * SEAT_FEATS..][..SEAT_FEATS], &logs[hud + slot * OPP_FEATS..][..OPP_FEATS]].concat();
                input.extend((1..MAX_SEATS).map(|offset| (slot == offset) as u8 as f32));
                input.extend((1..MAX_SEATS).map(|offset| (players == slot + offset) as u8 as f32));

                if reads {
                    input.extend(&logs[FEATS_LEN + HAND_FEATS + slot * SHOWN_FEATS..][..SHOWN_FEATS]);
                }

                for (index, value) in self.dense("opp.fc2", &self.dense("opp.fc1", &input, true), true).into_iter().enumerate() {
                    sum[index] += value;
                    most[index] = most[index].max(value);
                }
            }

            x.extend(sum);
            x.extend(most);
        } else {
            x.extend(self.dense("feats", &logs, true));
        }

        if self.0.contains_key("trunk1.weight") {
            x = self.dense("trunk2", &self.dense("trunk1", &x, true), true);
        } else {
            for block in (0..).map(|block| format!("blocks.{block}")).take_while(|block| self.0.contains_key(&format!("{block}.fc1.weight"))) {
                let hidden = self.dense(&format!("{block}.fc1"), &self.norm(&format!("{block}.norm"), &x), true);

                for (x, add) in x.iter_mut().zip(self.dense(&format!("{block}.fc2"), &hidden, false)) {
                    *x += add;
                }
            }

            x = self.norm("norm", &x).into_iter().map(|v| v.max(0.0)).collect();
        }

        self.dense("policy", &x, false)
    }
}
