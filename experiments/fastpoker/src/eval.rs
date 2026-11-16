// The same scores as poker/internals/hand.py's evaluate, packed into one number: the category in bits 20 and up, then the
// tuple's other values (2 to 14) four bits each, highest first. So a bigger number is a better hand, and equal hands are equal.
// Fewer than five cards (a board, for pool/noisy.py) get the right category, which is all that's read of them.
//
// A card is rank * 4 + suit, counting ranks from two and suits in the order of poker.card.Suit (spade, heart, diamond, club).

pub fn pack(category: u32, values: &[u32]) -> u32 {
    let mut score = category << 20;

    for (index, value) in values.iter().enumerate() {
        score |= value << (16 - 4 * index);
    }

    score
}

pub fn unpack(score: u32) -> Vec<u32> {
    let mut values = vec![score >> 20];
    values.extend((0..5).map(|index| (score >> (16 - 4 * index)) & 0xF).filter(|&value| value != 0));
    values
}

fn straight_high(ranks: u16) -> Option<u32> {
    // A bit for each value from 2 to 14 at bit value - 2, as below
    let ranks = (ranks as u32) << 1 | (ranks as u32) >> 12 & 1; // The ace also plays low, for A-2-3-4-5, at bit 0
    (5..=14).rev().find(|&high| ranks >> (high - 5) & 0x1F == 0x1F)
}

// The highest rank in a mask, as a value from 2 to 14, or 0 for none
fn high(ranks: u16) -> u32 {
    if ranks == 0 { 0 } else { 17 - ranks.leading_zeros() }
}

fn bit(value: u32) -> u16 {
    1 << (value - 2)
}

// The category, then the highest count ranks of each mask in turn. Masks of bits, so nothing is allocated.
fn score(category: u32, parts: &[(u16, usize)]) -> u32 {
    let (mut score, mut slot) = (category << 20, 0);

    for &(mut ranks, count) in parts {
        for _ in 0..count {
            if ranks == 0 {
                break;
            }

            let value = high(ranks);
            score |= value << (16 - 4 * slot);
            ranks &= !bit(value);
            slot += 1;
        }
    }

    score
}

pub fn evaluate(cards: &[u8]) -> u32 {
    let mut suits = [0u16; 4];
    let mut counts = [0u8; 13];

    for &card in cards {
        suits[(card & 3) as usize] |= 1 << (card >> 2);
        counts[(card >> 2) as usize] += 1;
    }

    let flush = suits.iter().copied().find(|suit| suit.count_ones() >= 5);

    if let Some(flush) = flush {
        if let Some(high) = straight_high(flush) {
            return pack(8, &[high]);
        }
    }

    // The ranks which appear exactly that many times
    let (mut quads, mut trips, mut pairs) = (0u16, 0u16, 0u16);

    for (rank, &count) in counts.iter().enumerate() {
        match count {
            4 => quads |= 1 << rank,
            3 => trips |= 1 << rank,
            2 => pairs |= 1 << rank,
            _ => {}
        }
    }

    let all = suits[0] | suits[1] | suits[2] | suits[3];

    if quads != 0 {
        let quad = high(quads);
        return score(7, &[(bit(quad), 1), (all & !bit(quad), 1)]);
    }

    if trips != 0 && (trips.count_ones() > 1 || pairs != 0) {
        let trip = high(trips);
        return pack(6, &[trip, high(trips & !bit(trip)).max(high(pairs))]);
    }

    if let Some(flush) = flush {
        return score(5, &[(flush, 5)]);
    }

    if let Some(high) = straight_high(all) {
        return pack(4, &[high]);
    }

    if trips != 0 {
        return score(3, &[(trips, 1), (all & !trips, 2)]);
    }

    if pairs.count_ones() >= 2 {
        let first = high(pairs);
        let second = high(pairs & !bit(first));
        return score(2, &[(bit(first), 1), (bit(second), 1), (all & !bit(first) & !bit(second), 1)]);
    }

    if pairs != 0 {
        return score(1, &[(pairs, 1), (all & !pairs, 3)]);
    }

    score(0, &[(all, 5)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(text: &str) -> u8 {
        let rank = "23456789TJQKA".find(&text[..1]).unwrap() as u8;
        let suit = "shdc".find(&text[1..]).unwrap() as u8;
        rank * 4 + suit
    }

    fn score(text: &str) -> Vec<u32> {
        unpack(evaluate(&text.split(' ').map(card).collect::<Vec<_>>()))
    }

    #[test]
    fn categories() {
        assert_eq!(score("Ah 2h 3h 4h 5h Kd Kc"), [8, 5]);
        assert_eq!(score("9s 9h 9d 9c 2s 3s 4s"), [7, 9, 4]);
        assert_eq!(score("9s 9h 9d 2c 2s 2h Ks"), [6, 9, 2]);
        assert_eq!(score("2s 5s 7s 9s Js Qs Kh"), [5, 12, 11, 9, 7, 5]);
        assert_eq!(score("As 2h 3d 4c 5s 9h 9d"), [4, 5]);
        assert_eq!(score("7s 7h 7d Ac 2s 3h 9d"), [3, 7, 14, 9]);
        assert_eq!(score("7s 7h 5d 5c 3s 3h 2d"), [2, 7, 5, 3]);
        assert_eq!(score("7s 7h Kd 5c 3s 2h 9d"), [1, 7, 13, 9, 5]);
        assert_eq!(score("Ks Qh 9d 5c 3s 2h 7d"), [0, 13, 12, 9, 7, 5]);
    }
}
