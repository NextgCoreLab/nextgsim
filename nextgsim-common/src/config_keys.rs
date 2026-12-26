//! Configuration keys that a file has and the program does not use (#912, #913).

use serde::de::DeserializeOwned;
use serde_yaml::Value;

/// A key that older versions of the simulator accepted and no code read.
pub(crate) struct WithoutEffect {
    /// The keys from the top of the file, joined with dots.
    pub(crate) path: &'static str,
    /// A value, as YAML, that asks for nothing. An absent value, `null`, `false`, an
    /// empty list and a block with `enabled: false` never do.
    pub(crate) neutral: Option<&'static str>,
}

impl WithoutEffect {
    pub(crate) const fn new(path: &'static str) -> Self {
        Self {
            path,
            neutral: None,
        }
    }

    pub(crate) const fn unless(path: &'static str, neutral: &'static str) -> Self {
        Self {
            path,
            neutral: Some(neutral),
        }
    }

    /// Whether `value` asks for something that does not happen.
    fn is_asked_for(&self, value: &Value) -> bool {
        let nothing = match value {
            Value::Null | Value::Bool(false) => true,
            Value::Sequence(items) => items.is_empty(),
            Value::Mapping(block) => block.get("enabled") == Some(&Value::Bool(false)),
            _ => false,
        };
        let neutral = self
            .neutral
            .and_then(|yaml| serde_yaml::from_str::<Value>(yaml).ok());
        !nothing && neutral.as_ref() != Some(value)
    }
}

/// Parses `yaml`, and says for each key that has no effect why. `demo` at the top
/// belongs to another loader, which refuses unknown keys itself.
pub(crate) fn parse_with_warnings<T: DeserializeOwned>(
    yaml: &str,
    without_effect: &[WithoutEffect],
) -> Result<(T, Vec<String>), serde_yaml::Error> {
    let mut unread = Vec::new();
    let config = serde_ignored::deserialize(serde_yaml::Deserializer::from_str(yaml), |path| {
        // An optional block is a "?" in the path.
        let path = path.to_string();
        let keys: Vec<&str> = path.split('.').filter(|key| *key != "?").collect();
        unread.push(keys.join("."));
    })?;
    if unread.is_empty() {
        return Ok((config, Vec::new()));
    }

    let file: Value = serde_yaml::from_str(yaml)?;
    let warnings = unread
        .iter()
        .filter(|path| *path != "demo")
        .filter_map(
            |path| match without_effect.iter().find(|k| k.path == path) {
                None => Some(format!(
                    "unknown key `{path}` is ignored: check its spelling"
                )),
                Some(key) => {
                    let value = path.split('.').try_fold(&file, |block, key| block.get(key));
                    value.filter(|value| key.is_asked_for(value)).map(|_| {
                        format!("`{path}` has no effect: the simulator does not implement it")
                    })
                }
            },
        )
        .collect();
    Ok((config, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    struct File {
        #[serde(default)]
        timer: u32,
        #[serde(default)]
        block: Option<Block>,
        #[serde(default)]
        list: Vec<Block>,
    }

    #[derive(Debug, Deserialize)]
    struct Block {
        #[serde(default)]
        name: String,
    }

    const OLD: &[WithoutEffect] = &[
        WithoutEffect::new("block.old"),
        WithoutEffect::unless("code", "[128, 0]"),
    ];

    fn warnings(yaml: &str) -> Vec<String> {
        parse_with_warnings::<File>(yaml, OLD).expect("loads").1
    }

    #[test]
    fn an_unknown_key_is_named_with_its_path_912() {
        let found = warnings("tmer: 5\nblock: {nam: a}\nlist: [{name: b}, {nmae: c}]\n");
        assert_eq!(found.len(), 3, "{found:?}");
        for (warning, path) in found.iter().zip(["`tmer`", "`block.nam`", "`list.1.nmae`"]) {
            assert!(
                warning.contains(path) && warning.contains("unknown"),
                "{warning}"
            );
        }
    }

    #[test]
    fn known_keys_and_the_demo_block_give_no_warning_912() {
        let yaml = "timer: 5\nblock: {name: a}\nlist: [{name: b}]\ndemo: {any: [1]}\n";
        let (file, found) = parse_with_warnings::<File>(yaml, OLD).expect("loads");
        assert_eq!((file.timer, file.list[0].name.as_str()), (5, "b"));
        assert_eq!(file.block.expect("there").name, "a");
        assert_eq!(found, Vec::<String>::new());
        assert_eq!(warnings("block: {demo: 1}\n").len(), 1, "only at the top");
    }

    #[test]
    fn a_key_without_effect_is_reported_only_when_it_asks_for_something_913() {
        for quiet in ["null", "false", "[]", "{enabled: false, x: 1}"] {
            assert_eq!(
                warnings(&format!("block: {{old: {quiet}}}\n")),
                Vec::<String>::new(),
                "{quiet}"
            );
        }
        for asked in ["true", "7", "[1]", "{enabled: true}", "{x: 1}"] {
            let found = warnings(&format!("block: {{old: {asked}}}\n"));
            assert_eq!(found.len(), 1, "{asked}");
            assert!(
                found[0].starts_with("`block.old` has no effect"),
                "{found:?}"
            );
        }
        assert_eq!(warnings("code: [0x80, 0x00]\n"), Vec::<String>::new());
        assert_eq!(warnings("code: [0x90, 0x00]\n").len(), 1);
    }

    /// The key can be a misspelt secret.
    #[test]
    fn a_warning_has_the_path_and_never_the_value_912() {
        let found = warnings("block: {kee: 5f3c, old: 5f3c}\nsecrt: [{pin: 5f3c}]\n");
        assert_eq!(found.len(), 3, "{found:?}");
        assert!(found.iter().all(|w| !w.contains("5f3c")), "{found:?}");
    }

    #[test]
    fn a_file_that_does_not_parse_is_an_error_912() {
        assert!(parse_with_warnings::<File>("timer: x\n", OLD).is_err());
    }
}
