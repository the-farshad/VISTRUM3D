//! Edits of model files that keep their formatting and comments, for the
//! model builder of the user interface.
//!
//! A path is a list of keys and array indices from the top of the file,
//! such as `["stage", 0, "fix"]`. Values are TOML values in text, such as
//! `{ region = { z = [0.0, 0.0] }, dof = "xyz" }`. Tables created at the top
//! of the file are written as sections (`[settings]`, `[[stage]]`), deeper
//! ones inline.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use toml_edit::{Array, ArrayOfTables, DocumentMut, InlineTable, Item, Table, Value};

/// A step of a path: a key or an array index.
#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum Step {
    Index(usize),
    Key(String),
}

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum Edit {
    /// Set the value at a path, creating the tables on the way.
    Set { path: Vec<Step>, value: String },
    /// Remove the value at a path.
    Remove { path: Vec<Step> },
    /// Append a value to the array at a path, creating the array; tables
    /// at the top of the file go to arrays of tables (`[[stage]]`).
    Push { path: Vec<Step>, value: String },
    /// Move element `from` of the array at a path to position `to`.
    Move { path: Vec<Step>, from: usize, to: usize },
}

/// Apply edits to the text of a model file.
pub fn apply(text: &str, edits: &[Edit]) -> Result<String> {
    let mut doc: DocumentMut = text.parse().context("the model is not valid TOML")?;
    for e in edits {
        apply_one(&mut doc, e).with_context(|| format!("edit {e:?}"))?;
    }
    Ok(doc.to_string())
}

enum Node<'a> {
    Table(&'a mut Table),
    Inline(&'a mut InlineTable),
    Array(&'a mut Array),
    Tables(&'a mut ArrayOfTables),
    Value,
}

fn item_node(it: &mut Item) -> Node<'_> {
    match it {
        Item::Table(t) => Node::Table(t),
        Item::ArrayOfTables(a) => Node::Tables(a),
        Item::Value(v) => value_node(v),
        Item::None => Node::Value,
    }
}

fn value_node(v: &mut Value) -> Node<'_> {
    match v {
        Value::InlineTable(t) => Node::Inline(t),
        Value::Array(a) => Node::Array(a),
        _ => Node::Value,
    }
}

/// The node at a path; missing tables are created when `create` (sections
/// at the top, inline tables below).
fn walk<'a>(doc: &'a mut DocumentMut, path: &[Step], create: bool) -> Result<Node<'a>> {
    let mut node = Node::Table(doc.as_table_mut());
    for (depth, step) in path.iter().enumerate() {
        node = match (node, step) {
            (Node::Table(t), Step::Key(k)) => {
                if create && !t.contains_key(k) {
                    let new = if depth == 0 { Item::Table(Table::new()) } else { Item::Value(InlineTable::new().into()) };
                    t.insert(k, new);
                }
                item_node(t.get_mut(k).with_context(|| format!("no {k}"))?)
            }
            (Node::Inline(t), Step::Key(k)) => {
                if create && !t.contains_key(k) {
                    t.insert(k, InlineTable::new().into());
                }
                value_node(t.get_mut(k).with_context(|| format!("no {k}"))?)
            }
            (Node::Tables(a), Step::Index(i)) => Node::Table(a.get_mut(*i).with_context(|| format!("no element {i}"))?),
            (Node::Array(a), Step::Index(i)) => value_node(a.get_mut(*i).with_context(|| format!("no element {i}"))?),
            (_, s) => bail!("the path does not fit the model at {s:?}"),
        };
    }
    Ok(node)
}

fn parse_value(text: &str) -> Result<Value> {
    let mut v: Value = text.parse().map_err(|e| anyhow::anyhow!("not a TOML value: {text}: {e}"))?;
    v.decor_mut().clear();
    Ok(v)
}

/// A table for a section from an inline table value.
fn section(v: Value) -> Result<Table> {
    match v {
        Value::InlineTable(t) => Ok(t.into_table()),
        _ => bail!("expected a table"),
    }
}

/// Replace a value, keeping the spaces and comments around the old one.
fn replace(old: &mut Value, mut new: Value) {
    *new.decor_mut() = old.decor().clone();
    *old = new;
}

/// Arrays of two or more inline tables: one element per line.
fn tidy(a: &mut Array) {
    if a.len() >= 2 && a.iter().all(Value::is_inline_table) {
        for v in a.iter_mut() {
            v.decor_mut().set_prefix("\n  ");
            v.decor_mut().set_suffix("");
        }
        a.set_trailing_comma(true);
        a.set_trailing("\n");
    }
}

fn split(path: &[Step]) -> Result<(&[Step], &Step)> {
    match path.split_last() {
        Some((last, parent)) => Ok((parent, last)),
        None => bail!("empty path"),
    }
}

fn apply_one(doc: &mut DocumentMut, e: &Edit) -> Result<()> {
    match e {
        Edit::Set { path, value } => {
            let (parent, last) = split(path)?;
            let top = parent.is_empty();
            let v = parse_value(value)?;
            match (walk(doc, parent, true)?, last) {
                (Node::Table(t), Step::Key(k)) => match t.get_mut(k) {
                    Some(Item::Value(old)) => replace(old, v),
                    Some(Item::Table(old)) => {
                        let mut new = section(v)?;
                        new.set_position(old.position());
                        *new.decor_mut() = old.decor().clone();
                        *old = new;
                    }
                    _ if top && v.is_inline_table() => {
                        t.insert(k, Item::Table(section(v)?));
                    }
                    _ => {
                        t.insert(k, Item::Value(v));
                    }
                },
                (Node::Inline(t), Step::Key(k)) => match t.get_mut(k) {
                    Some(old) => replace(old, v),
                    None => {
                        t.insert(k, v);
                    }
                },
                (Node::Array(a), Step::Index(i)) => {
                    replace(a.get_mut(*i).with_context(|| format!("no element {i}"))?, v);
                    tidy(a);
                }
                (Node::Tables(a), Step::Index(i)) => {
                    let old = a.get_mut(*i).with_context(|| format!("no element {i}"))?;
                    let mut new = section(v)?;
                    new.set_position(old.position());
                    *new.decor_mut() = old.decor().clone();
                    *old = new;
                }
                (_, s) => bail!("the path does not fit the model at {s:?}"),
            }
        }
        Edit::Remove { path } => {
            let (parent, last) = split(path)?;
            match (walk(doc, parent, false)?, last) {
                (Node::Table(t), Step::Key(k)) => {
                    t.remove(k).with_context(|| format!("no {k}"))?;
                }
                (Node::Inline(t), Step::Key(k)) => {
                    t.remove(k).with_context(|| format!("no {k}"))?;
                }
                (Node::Array(a), Step::Index(i)) if *i < a.len() => {
                    a.remove(*i);
                    tidy(a);
                }
                (Node::Tables(a), Step::Index(i)) if *i < a.len() => {
                    a.remove(*i);
                }
                (_, s) => bail!("nothing to remove at {s:?}"),
            }
        }
        Edit::Push { path, value } => {
            let (parent, last) = split(path)?;
            let top = parent.is_empty();
            let v = parse_value(value)?;
            let Step::Key(k) = last else { bail!("arrays are pushed to by key") };
            let exists = match walk(doc, parent, true)? {
                Node::Table(t) => t.contains_key(k),
                Node::Inline(t) => t.contains_key(k),
                _ => bail!("the path does not fit the model at {k}"),
            };
            if !exists {
                // A new array: of tables at the top, else inline.
                let new: Item = if top && v.is_inline_table() {
                    Item::ArrayOfTables(ArrayOfTables::new())
                } else {
                    Item::Value(Array::new().into())
                };
                match walk(doc, parent, false)? {
                    Node::Table(t) => {
                        t.insert(k, new);
                    }
                    Node::Inline(t) => {
                        t.insert(k, new.into_value().map_err(|_| anyhow::anyhow!("an inline array"))?);
                    }
                    _ => unreachable!("checked above"),
                }
            }
            match walk(doc, path, false)? {
                Node::Tables(a) => a.push(section(v)?),
                Node::Array(a) => {
                    a.push_formatted(v);
                    if a.len() == 1 {
                        a.fmt();
                    }
                    tidy(a);
                }
                _ => bail!("{k} is not an array"),
            }
        }
        Edit::Move { path, from, to } => {
            let (from, to) = (*from, *to);
            match walk(doc, path, false)? {
                Node::Array(a) => {
                    anyhow::ensure!(from < a.len() && to < a.len(), "no element {}", from.max(to));
                    let v = a.remove(from);
                    a.insert_formatted(to, v);
                    tidy(a);
                }
                Node::Tables(a) => {
                    anyhow::ensure!(from < a.len() && to < a.len(), "no element {}", from.max(to));
                    // Swap neighbors along the way; the file keeps the
                    // places of the sections, so their positions stay.
                    let step = |i: usize, j: usize, a: &mut ArrayOfTables| {
                        let (pi, pj) = (a.get(i).unwrap().position(), a.get(j).unwrap().position());
                        let ti = std::mem::take(a.get_mut(i).unwrap());
                        let tj = std::mem::replace(a.get_mut(j).unwrap(), ti);
                        *a.get_mut(i).unwrap() = tj;
                        a.get_mut(i).unwrap().set_position(pi);
                        a.get_mut(j).unwrap().set_position(pj);
                    };
                    let mut i = from;
                    while i < to {
                        step(i, i + 1, a);
                        i += 1;
                    }
                    while i > to {
                        step(i, i - 1, a);
                        i -= 1;
                    }
                }
                _ => bail!("not an array"),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = r#"# A column
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, 20]   # one column

[[material]]
name = "soil"
model = "elastic"
young = 1.0e8   # Pa
poisson = 0.25

[[stage]]
name = "gravity"
assign = [{ material = "soil" }]
fix = [{ region = { z = [0.0, 0.0] }, dof = "xyz" }]
solve = { ratio = 1.0e-7 }

[[stage]]
name = "load"
pressure = [{ region = { z = [10.0, 10.0] }, value = 1.0e5 }]
"#;

    fn edit(text: &str, json: &str) -> String {
        let edits: Vec<Edit> = serde_json::from_str(json).unwrap();
        let out = apply(text, &edits).unwrap();
        crate::model::Model::parse(&out).unwrap_or_else(|e| panic!("{e:#}\n{out}"));
        out
    }

    #[test]
    fn values_change_and_keep_their_comments() {
        let out = edit(MODEL, r#"[{"op": "set", "path": ["material", 0, "young"], "value": "2.0e8"},
            {"op": "set", "path": ["mesh", "cells"], "value": "[2, 2, 20]"}]"#);
        assert!(out.contains("young = 2.0e8   # Pa\n"), "{out}");
        assert!(out.contains("cells = [2, 2, 20]   # one column\n"), "{out}");
        assert!(out.starts_with("# A column\n[mesh]\n"));
    }

    #[test]
    fn new_tables_are_sections_at_the_top_and_inline_below() {
        let out = edit(MODEL, r#"[{"op": "set", "path": ["settings", "gravity"], "value": "[0.0, 0.0, -9.81]"},
            {"op": "set", "path": ["stage", 1, "solve", "ratio"], "value": "1.0e-6"},
            {"op": "set", "path": ["history"], "value": "{ interval = 50 }"}]"#);
        assert!(out.contains("[settings]\ngravity = [0.0, 0.0, -9.81]\n"), "{out}");
        assert!(out.contains("solve = { ratio = 1.0e-6 }"), "{out}");
        assert!(out.contains("[history]\ninterval = 50\n"), "{out}");
    }

    #[test]
    fn arrays_grow_shrink_and_reorder() {
        let out = edit(MODEL, r#"[{"op": "push", "path": ["stage", 0, "fix"], "value": "{ region = { x = [0.0, 0.0] }, dof = \"x\" }"},
            {"op": "push", "path": ["stage", 1, "free"], "value": "{ region = { x = [0.0, 0.0] }, dof = \"x\" }"},
            {"op": "push", "path": ["stage"], "value": "{ name = \"more\", solve = { steps = 100 } }"},
            {"op": "push", "path": ["group"], "value": "{ name = \"top\", region = { z = [5.0, 10.0] } }"}]"#);
        assert!(
            out.contains("fix = [\n  { region = { z = [0.0, 0.0] }, dof = \"xyz\" },\n  { region = { x = [0.0, 0.0] }, dof = \"x\" },\n]"),
            "{out}"
        );
        assert!(out.contains("free = [{ region = { x = [0.0, 0.0] }, dof = \"x\" }]"), "{out}");
        assert!(out.contains("[[stage]]\nname = \"more\"\nsolve = { steps = 100 }\n"), "{out}");
        assert!(out.contains("[[group]]\nname = \"top\""), "{out}");
        let m = crate::model::Model::parse(&out).unwrap();
        assert_eq!(m.stage.len(), 3);
        let out = edit(&out, r#"[{"op": "move", "path": ["stage"], "from": 2, "to": 0},
            {"op": "remove", "path": ["stage", 1, "fix", 0]},
            {"op": "remove", "path": ["stage", 2, "pressure"]}]"#);
        let m = crate::model::Model::parse(&out).unwrap();
        let names: Vec<&str> = m.stage.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["more", "gravity", "load"]);
        assert_eq!(m.stage[1].fix.len(), 1);
        assert!(m.stage[2].pressure.is_empty());
        let out = edit(&out, r#"[{"op": "remove", "path": ["stage", 0]}]"#);
        assert_eq!(crate::model::Model::parse(&out).unwrap().stage.len(), 2);
    }

    #[test]
    fn bad_edits_are_refused() {
        for json in [
            r#"[{"op": "set", "path": ["material", 5, "young"], "value": "1.0"}]"#,
            r#"[{"op": "set", "path": ["mesh", "cells"], "value": "[2, 2"}]"#,
            r#"[{"op": "remove", "path": ["nothing"]}]"#,
            r#"[{"op": "push", "path": ["mesh", "type"], "value": "1"}]"#,
        ] {
            let edits: Vec<Edit> = serde_json::from_str(json).unwrap();
            assert!(apply(MODEL, &edits).is_err(), "{json}");
        }
    }
}
