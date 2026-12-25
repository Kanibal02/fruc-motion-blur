//! Why no graphics card of this PC can run the engine, in words for the person in front of it.

pub use fmb_native::Card;

const NVIDIA: u32 = 0x10de;
const NEEDED: &str = "an NVIDIA RTX 30 series card or newer";

/// The card is of a generation that offers its optical flow to Vulkan (Ampere and later). Only the
/// wording depends on it: whether a card works is always tested.
fn new_enough(c: &Card) -> bool {
    c.vendor == NVIDIA && (c.model >= 0x2200 || (0x20b0..0x2100).contains(&c.model))
}

/// Three lines: what is wrong, what to do about it, and the cards that were found. `chosen` is
/// the card picked in the settings, if one was.
pub fn problem(cards: &[Card], chosen: Option<usize>) -> String {
    let real: Vec<&Card> = cards.iter().filter(|c| !c.software).collect();
    let nvidia: Vec<&&Card> = real.iter().filter(|c| c.vendor == NVIDIA).collect();
    let (title, text) = if let Some(good) = cards.iter().find(|c| c.reject.is_none()) {
        let wrong = chosen.and_then(|i| cards.iter().find(|c| c.index == i));
        let wrong = wrong.map_or("The chosen card".to_owned(), |c| format!("The {}", c.name));
        (
            "The wrong graphics card is chosen".to_owned(),
            format!(
                "{wrong} can't be used, but the {} can: set \"Device\" on the Flow tab to 0 \
                 (automatic).",
                good.name
            ),
        )
    } else if let Some(c) = nvidia.iter().find(|c| new_enough(c)) {
        (
            "Your NVIDIA driver needs an update".to_owned(),
            format!(
                "The {} can run this program, but its driver lacks something the program needs. \
                 Install the newest driver from nvidia.com, restart the PC and try again.",
                c.name
            ),
        )
    } else if let Some(c) = nvidia.first() {
        (
            "This graphics card is too old for motion blur".to_owned(),
            format!(
                "The {} doesn't offer the motion hardware this program works with. It needs {NEEDED}.",
                c.name
            ),
        )
    } else if let Some(c) = real.first() {
        (
            "This graphics card can't make motion blur".to_owned(),
            format!(
                "This program works with motion hardware that only NVIDIA cards have: it needs \
                 {NEEDED}. The {} can't be used. If this PC has an NVIDIA card too, install its \
                 newest driver.",
                c.name
            ),
        )
    } else {
        (
            "No usable graphics card was found".to_owned(),
            format!("This program needs {NEEDED}, with its newest driver installed."),
        )
    };
    let found: Vec<String> = real
        .iter()
        .map(|c| match &c.reject {
            Some(why) => format!("{} ({why})", c.name),
            None => format!("{} (works)", c.name),
        })
        .collect();
    let found = if found.is_empty() {
        "nothing".to_owned()
    } else {
        found.join(", ")
    };
    format!("{title}\n{text}\nFound: {found}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(index: usize, name: &str, vendor: u32, model: u32, works: bool) -> Card {
        Card {
            index,
            name: name.into(),
            vendor,
            model,
            software: name.contains("llvmpipe"),
            reject: (!works).then(|| "no VK_NV_optical_flow".into()),
        }
    }

    fn title(cards: &[Card], chosen: Option<usize>) -> String {
        let text = problem(cards, chosen);
        assert_eq!(text.lines().count(), 3, "{text}");
        text.lines().next().unwrap_or_default().to_owned()
    }

    #[test]
    fn says_what_is_wrong_with_the_card() {
        let amd = card(0, "AMD Radeon RX 6800", 0x1002, 0x73bf, false);
        let igpu = card(1, "Intel(R) UHD Graphics 770", 0x8086, 0x4680, false);
        let soft = card(2, "llvmpipe", 0x10005, 0, false);
        for cards in [
            vec![amd.clone()],
            vec![igpu.clone(), soft.clone()],
            vec![amd, igpu.clone()],
        ] {
            assert!(title(&cards, None).contains("can't make"), "{cards:?}");
        }
        for (name, model) in [
            ("NVIDIA GeForce RTX 2080 Ti", 0x1e07),
            ("NVIDIA GeForce GTX 1660 SUPER", 0x21c4),
            ("NVIDIA GeForce GTX 1060 6GB", 0x1c03),
        ] {
            let old = card(0, name, NVIDIA, model, false);
            assert!(
                title(&[igpu.clone(), old.clone()], None).contains("too old"),
                "{name}"
            );
            assert!(problem(&[old], None).contains(name));
        }
        for (name, model) in [
            ("NVIDIA GeForce RTX 3060", 0x2503),
            ("NVIDIA GeForce RTX 4090", 0x2684),
            ("NVIDIA GeForce RTX 5070 Ti", 0x2c05),
        ] {
            let new = card(1, name, NVIDIA, model, false);
            assert!(
                title(&[igpu.clone(), new], None).contains("driver"),
                "{name}"
            );
        }
        let good = card(0, "NVIDIA GeForce RTX 3060", NVIDIA, 0x2503, true);
        let text = problem(&[good, igpu], Some(1));
        assert!(
            text.contains("wrong") && text.contains("Flow tab"),
            "{text}"
        );
        assert!(title(&[], None).contains("No usable"));
        assert!(title(&[soft], None).contains("No usable"));
    }
}
