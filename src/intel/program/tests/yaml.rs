//! The YAML subset reader on its own.

use super::is_bad;
use crate::intel::program::yaml::{MAX_DEPTH, Value, parse};

fn plain(s: &str) -> Value {
    Value::Scalar {
        text: s.into(),
        quoted: false,
    }
}

fn quoted(s: &str) -> Value {
    Value::Scalar {
        text: s.into(),
        quoted: true,
    }
}

fn map(entries: &[(&str, Value)]) -> Value {
    Value::Map(
        entries
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect(),
    )
}

#[test]
fn block_structure() {
    let text = "\
# leading comment
---
a: 1   # trailing comment
b:
  c: x
  d:
    - 1
    - two
e:
- k: v
  l:    w
-   m: 1
    n: 2
- - nested
  - seq
-
  deep: yes
- # empty entry
f:
g: ~
h: [1, 0x1F, -3 ]  # flow
i: []
...

# trailing comment
";
    let want = map(&[
        ("a", plain("1")),
        (
            "b",
            map(&[
                ("c", plain("x")),
                ("d", Value::Seq(vec![plain("1"), plain("two")])),
            ]),
        ),
        (
            "e",
            Value::Seq(vec![
                map(&[("k", plain("v")), ("l", plain("w"))]),
                map(&[("m", plain("1")), ("n", plain("2"))]),
                Value::Seq(vec![plain("nested"), plain("seq")]),
                map(&[("deep", plain("yes"))]),
                Value::Null,
            ]),
        ),
        ("f", Value::Null),
        ("g", Value::Null),
        (
            "h",
            Value::Seq(vec![plain("1"), plain("0x1F"), plain("-3")]),
        ),
        ("i", Value::Seq(vec![])),
    ]);
    assert_eq!(parse(text).unwrap(), want);
    // CRLF line ends read the same.
    assert_eq!(parse(&text.replace('\n', "\r\n")).unwrap(), want);
    assert_eq!(parse("").unwrap(), Value::Null);
    assert_eq!(parse("# only a comment\n").unwrap(), Value::Null);
}

#[test]
fn scalars() {
    let v = parse(
        "s: 'it''s # not a comment'\n\
         d: \"a\\\"b\\\\c\\n\"\n\
         u: http://x.y/z\n\
         sp: two words\n\
         neg: -12\n\
         dash: -x\n\
         e: ''\n",
    )
    .unwrap();
    let Value::Map(m) = &v else { panic!("{v:?}") };
    assert_eq!(m[0].1, quoted("it's # not a comment"));
    assert_eq!(m[1].1, quoted("a\"b\\c\n"));
    assert_eq!(m[2].1, plain("http://x.y/z"));
    assert_eq!(m[3].1, plain("two words"));
    assert_eq!(m[4].1.int("neg").unwrap(), -12);
    assert_eq!(m[5].1, plain("-x"));
    assert_eq!(m[6].1, quoted(""));
}

#[test]
fn typed_access() {
    assert_eq!(plain("0x7fffffff").int("").unwrap(), 0x7fff_ffff);
    assert_eq!(plain("0o17").int("").unwrap(), 15);
    assert_eq!(plain("+5").int("").unwrap(), 5);
    assert_eq!(plain("-0").int("").unwrap(), 0);
    for bad in [
        "",
        "-",
        "0x",
        "0xg",
        "1.5",
        "1e3",
        "12a",
        "- 1",
        "99999999999999999999",
    ] {
        assert!(is_bad(plain(bad).int(bad)), "{bad}");
    }
    // A quoted number is a string (core schema).
    assert!(is_bad(quoted("1").int("")));
    assert_eq!(quoted("1").str("").unwrap(), "1");
    for t in ["true", "True", "TRUE"] {
        assert!(plain(t).bool("").unwrap());
    }
    for f in ["false", "False", "FALSE"] {
        assert!(!plain(f).bool("").unwrap());
    }
    for bad in ["yes", "1", "tRUE"] {
        assert!(is_bad(plain(bad).bool("")), "{bad}");
    }
    assert!(is_bad(quoted("true").bool("")));
    assert_eq!(Value::Null.seq("").unwrap().len(), 0);
    assert_eq!(Value::Null.map("").unwrap().len(), 0);
    assert!(is_bad(plain("x").seq("")));
    assert!(is_bad(plain("x").map("")));
    assert!(is_bad(Value::Null.str("")));
}

#[test]
fn rejects_outside_the_subset() {
    let deep = (0..=MAX_DEPTH + 1).fold(String::new(), |mut s, i| {
        s.push_str(&" ".repeat(i));
        s.push_str("- \n");
        s
    }) + &" ".repeat(MAX_DEPTH + 2)
        + "x\n";
    let cases = [
        "a:\tb\n",
        "\ta: b\n",
        "a: &x 1\n",
        "a: *x\n",
        "a: !!str 1\n",
        "a: |\n  text\n",
        "a: >\n  text\n",
        "a: {b: 1}\n",
        "a: [[1]]\n",
        "a: [1, [2]]\n",
        "a: [1,]\n",
        "a: [1, 2\n",
        "a: 1\na: 2\n",
        "a: 1\n---\nb: 2\n",
        "--- a: 1\n",
        "%YAML 1.2\n---\na: 1\n",
        "a: 1\n...\nb: 2\n",
        "a: multi\n  line\n",
        "a:\n  b: 1\n c: 2\n",
        "a: 1\n  b: 2\n",
        "- a\nb: 1\n",
        "a: 'open\n",
        "a: \"open\n",
        "a: \"\\x41\"\n",
        "a: 'x' y\n",
        "a: 'x'# c\n",
        "? a\n: b\n",
        "a: b: c\n",
        "a: - b\n",
        "just a scalar\n",
        "'quoted key': 1\n",
        "a: @x\n",
        "a: `x`\n",
        &deep,
    ];
    for c in cases {
        assert!(is_bad(parse(c)), "{c:?}");
    }
    // The depth limit is the only thing wrong with `deep`.
    let shallow = "- \n - \n  - x\n";
    assert_eq!(
        parse(shallow).unwrap(),
        Value::Seq(vec![Value::Seq(vec![Value::Seq(vec![plain("x")])])])
    );
}
