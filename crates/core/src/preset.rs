/// Default Unicode block/shade characters excluded unless explicitly allowed.
pub const DEFAULT_BLOCK_BLACKLIST: &str = "█▓▒░▐▌▄▀■";

/// Resolves a named character set preset into its whitelist string.
/// Supported presets: `"simple"`, `"ascii"`, `"extended"`, `"cjk"`.
pub fn resolve_preset(name: &str) -> Option<String> {
    match name {
        "simple" => Some("@#*+=-:. ".to_string()),
        "ascii" => Some(
            r##" !"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~"##
                .to_string(),
        ),
        "extended" => Some(
            r##" !"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ"##
                .to_string(),
        ),
        "cjk" => {
            let mut s = String::with_capacity((0x9FFF - 0x4E00 + 2) * 3);
            // Full-width ideographic space (U+3000) matches CJK advance width
            s.push('\u{3000}');
            for code in 0x4E00..=0x9FFF {
                if let Some(c) = std::char::from_u32(code) {
                    s.push(c);
                }
            }
            Some(s)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_include_background_space() {
        assert!(resolve_preset("simple").unwrap().contains(' '));
        assert!(resolve_preset("ascii").unwrap().contains(' '));
        assert!(resolve_preset("extended").unwrap().contains(' '));
        assert!(resolve_preset("cjk").unwrap().contains('\u{3000}'));
        assert!(resolve_preset("unknown").is_none());
    }
}
