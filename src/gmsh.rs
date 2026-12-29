//! Reader for Gmsh ASCII mesh files (MSH 2.2 and 4.1).
//!
//! Volume elements become zones; their physical volume names become zone
//! groups. Lower-dimensional elements in physical groups (surfaces, curves,
//! points) become named grid-point sets for boundary conditions. The file is
//! read as a stream, so memory use is that of the mesh itself.

use crate::mesh::{Mesh, ZoneType};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, HashMap};
use std::io::BufRead;

fn zone_type(code: u32) -> Option<ZoneType> {
    match code {
        4 => Some(ZoneType::Tet),
        5 => Some(ZoneType::Hex),
        6 => Some(ZoneType::Wedge),
        7 => Some(ZoneType::Pyramid),
        _ => None,
    }
}

/// Dimension and node count of the linear Gmsh element types.
fn element_kind(code: u32) -> Result<(u32, usize)> {
    Ok(match code {
        15 => (0, 1), // point
        1 => (1, 2),  // line
        2 => (2, 3),  // triangle
        3 => (2, 4),  // quadrangle
        4 => (3, 4),
        5 => (3, 8),
        6 => (3, 6),
        7 => (3, 5),
        _ => bail!("unsupported Gmsh element type {code} (use linear elements)"),
    })
}

/// Whitespace-separated tokens of a text stream, read line by line.
struct Tokens<R> {
    r: R,
    line: String,
    pos: usize,
    lineno: usize,
}

impl<R: BufRead> Tokens<R> {
    fn new(r: R) -> Self {
        Tokens {
            r,
            line: String::new(),
            pos: 0,
            lineno: 0,
        }
    }

    fn fill(&mut self) -> Result<bool> {
        self.line.clear();
        self.pos = 0;
        self.lineno += 1;
        let n = self
            .r
            .read_line(&mut self.line)
            .map_err(|_| anyhow::anyhow!("not an ASCII Gmsh file (binary files are not supported)"))?;
        Ok(n > 0)
    }

    /// Next token, or None at the end of the stream.
    fn token(&mut self) -> Result<Option<&str>> {
        loop {
            let rest = &self.line[self.pos..];
            let t = rest.trim_start();
            if !t.is_empty() {
                let start = self.line.len() - t.len();
                let end = start + t.find(char::is_whitespace).unwrap_or(t.len());
                self.pos = end;
                return Ok(Some(&self.line[start..end]));
            }
            if !self.fill()? {
                return Ok(None);
            }
        }
    }

    fn next<T: std::str::FromStr>(&mut self) -> Result<T> {
        let line = self.lineno;
        let t = self
            .token()?
            .with_context(|| format!("unexpected end of the Gmsh file after line {line}"))?;
        t.parse::<T>()
            .ok()
            .with_context(|| format!("bad number '{t}' in line {line} of the Gmsh file"))
    }

    /// The rest of the current line.
    fn rest(&mut self) -> String {
        let s = self.line[self.pos..].trim().to_string();
        self.pos = self.line.len();
        s
    }

    fn expect_end(&mut self, section: &str) -> Result<()> {
        let end = format!("$End{section}");
        match self.token()? {
            Some(t) if t == end => Ok(()),
            _ => bail!("expected {end} in line {} of the Gmsh file", self.lineno),
        }
    }
}

/// Grid-point tags to mesh indices: a table when the tags are dense.
enum TagIndex {
    Dense(Vec<u64>),
    Sparse(HashMap<u64, u64>),
}

impl TagIndex {
    fn new(tags: &[u64]) -> Result<TagIndex> {
        let max = tags.iter().copied().max().unwrap_or(0);
        let mut idx = if max as usize <= 2 * tags.len() + 16 {
            TagIndex::Dense(vec![u64::MAX; max as usize + 1])
        } else {
            TagIndex::Sparse(HashMap::with_capacity(tags.len()))
        };
        for (i, &t) in tags.iter().enumerate() {
            let dup = match &mut idx {
                TagIndex::Dense(v) => std::mem::replace(&mut v[t as usize], i as u64) != u64::MAX,
                TagIndex::Sparse(m) => m.insert(t, i as u64).is_some(),
            };
            ensure!(!dup, "duplicate Gmsh node tag {t}");
        }
        Ok(idx)
    }

    fn get(&self, tag: u64) -> Result<u64> {
        let i = match self {
            TagIndex::Dense(v) => v.get(tag as usize).copied().unwrap_or(u64::MAX),
            TagIndex::Sparse(m) => m.get(&tag).copied().unwrap_or(u64::MAX),
        };
        ensure!(i != u64::MAX, "element refers to missing node {tag}");
        Ok(i)
    }
}

pub fn read(path: &std::path::Path) -> Result<Mesh> {
    let f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    parse_stream(std::io::BufReader::with_capacity(1 << 20, f))
        .with_context(|| format!("parsing {}", path.display()))
}

pub fn parse(text: &str) -> Result<Mesh> {
    parse_stream(text.as_bytes())
}

fn parse_stream(r: impl BufRead) -> Result<Mesh> {
    let mut t = Tokens::new(r);
    let mut version = 0.0f64;
    let mut names: HashMap<(u32, i64), String> = HashMap::new();
    let phys_name = |names: &HashMap<(u32, i64), String>, dim: u32, tag: i64| {
        names
            .get(&(dim, tag))
            .cloned()
            .unwrap_or_else(|| format!("physical{dim}_{tag}"))
    };
    // Entity -> physical tags (MSH 4).
    let mut ent_phys: HashMap<(u32, i64), Vec<i64>> = HashMap::new();
    let mut tags: Vec<u64> = Vec::new();
    let mut mesh = Mesh::default();
    let mut index: Option<TagIndex> = None;
    let mut sets: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    // Volume entity -> physical tag it was first listed with (MSH 2 lists an
    // element once per physical group).
    let mut entity_group: HashMap<i64, i64> = HashMap::new();

    while let Some(tok) = t.token()? {
        let tok = tok.to_string();
        let section = tok
            .strip_prefix('$')
            .with_context(|| format!("unexpected '{tok}' in line {} of the Gmsh file", t.lineno))?
            .to_string();
        match section.as_str() {
            "MeshFormat" => {
                version = t.next()?;
                let file_type: u32 = t.next()?;
                ensure!(
                    file_type == 0,
                    "binary Gmsh files are not supported; save the mesh as ASCII"
                );
                t.next::<u32>()?;
                ensure!(
                    (2.0..5.0).contains(&version),
                    "unsupported Gmsh version {version}"
                );
                t.expect_end(&section)?;
            }
            "PhysicalNames" => {
                let n: usize = t.next()?;
                for _ in 0..n {
                    let dim: u32 = t.next()?;
                    let tag: i64 = t.next()?;
                    let name = t.rest().trim_matches('"').to_string();
                    names.insert((dim, tag), name);
                }
                t.expect_end(&section)?;
            }
            "Entities" if version >= 4.0 => {
                let counts: [usize; 4] = [t.next()?, t.next()?, t.next()?, t.next()?];
                for (dim, &cnt) in counts.iter().enumerate() {
                    for _ in 0..cnt {
                        let tag: i64 = t.next()?;
                        for _ in 0..if dim == 0 { 3 } else { 6 } {
                            t.next::<f64>()?;
                        }
                        let np: usize = t.next()?;
                        let mut ph = Vec::with_capacity(np);
                        for _ in 0..np {
                            ph.push(t.next::<i64>()?);
                        }
                        if dim > 0 {
                            let nb: usize = t.next()?;
                            for _ in 0..nb {
                                t.next::<i64>()?;
                            }
                        }
                        ent_phys.insert((dim as u32, tag), ph);
                    }
                }
                t.expect_end(&section)?;
            }
            "Nodes" => {
                if version >= 4.0 {
                    let nblocks: usize = t.next()?;
                    let total: usize = t.next()?;
                    t.next::<u64>()?;
                    t.next::<u64>()?;
                    tags.reserve(total);
                    mesh.nodes.reserve(total);
                    for _ in 0..nblocks {
                        t.next::<u32>()?;
                        t.next::<i64>()?;
                        let parametric: u32 = t.next()?;
                        ensure!(parametric == 0, "parametric Gmsh nodes are not supported");
                        let n: usize = t.next()?;
                        for _ in 0..n {
                            tags.push(t.next()?);
                        }
                        for _ in 0..n {
                            mesh.nodes.push([t.next()?, t.next()?, t.next()?]);
                        }
                    }
                } else {
                    let n: usize = t.next()?;
                    tags.reserve(n);
                    mesh.nodes.reserve(n);
                    for _ in 0..n {
                        tags.push(t.next()?);
                        mesh.nodes.push([t.next()?, t.next()?, t.next()?]);
                    }
                }
                index = Some(TagIndex::new(&tags)?);
                tags = Vec::new();
                t.expect_end(&section)?;
            }
            "Elements" => {
                let index = index.as_ref().context("$Elements before $Nodes")?;
                let mut ids = [0u64; 8];
                if version >= 4.0 {
                    let nblocks: usize = t.next()?;
                    let total: usize = t.next()?;
                    t.next::<u64>()?;
                    t.next::<u64>()?;
                    mesh.zone_type.reserve(total);
                    for _ in 0..nblocks {
                        let dim: u32 = t.next()?;
                        let tag: i64 = t.next()?;
                        let etype: u32 = t.next()?;
                        let n: usize = t.next()?;
                        let (edim, nn) = element_kind(etype)?;
                        ensure!(edim == dim, "element type {etype} in an entity of dimension {dim}");
                        let phys = ent_phys.get(&(dim, tag)).cloned().unwrap_or_default();
                        let group = if dim == 3 {
                            let name = match phys.first() {
                                Some(&p) => phys_name(&names, 3, p),
                                None => format!("volume{tag}"),
                            };
                            Some(mesh.group_index(&name))
                        } else {
                            None
                        };
                        let set_names: Vec<String> =
                            phys.iter().map(|&p| phys_name(&names, dim, p)).collect();
                        for _ in 0..n {
                            t.next::<u64>()?;
                            for id in ids.iter_mut().take(nn) {
                                *id = index.get(t.next()?)?;
                            }
                            match group {
                                Some(g) => mesh.push_zone(zone_type(etype).unwrap(), &ids[..nn], g),
                                None => {
                                    for name in &set_names {
                                        sets.entry(name.clone()).or_default().extend(&ids[..nn]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let n: usize = t.next()?;
                    for _ in 0..n {
                        t.next::<u64>()?;
                        let etype: u32 = t.next()?;
                        let ntags: usize = t.next()?;
                        let mut etags = [0i64; 2];
                        for k in 0..ntags {
                            let v: i64 = t.next()?;
                            if k < 2 {
                                etags[k] = v;
                            }
                        }
                        let (dim, nn) = element_kind(etype)?;
                        for id in ids.iter_mut().take(nn) {
                            *id = index.get(t.next()?)?;
                        }
                        let (phys, entity) = (etags[0], etags[1]);
                        if dim == 3 {
                            if *entity_group.entry(entity).or_insert(phys) != phys {
                                continue; // the element listed again for another group
                            }
                            let name = if phys != 0 {
                                phys_name(&names, 3, phys)
                            } else {
                                format!("volume{entity}")
                            };
                            let g = mesh.group_index(&name);
                            mesh.push_zone(zone_type(etype).unwrap(), &ids[..nn], g);
                        } else if phys != 0 {
                            sets.entry(phys_name(&names, dim, phys))
                                .or_default()
                                .extend(&ids[..nn]);
                        }
                    }
                }
                t.expect_end(&section)?;
            }
            _ => {
                // Sections not needed for the mesh.
                let end = format!("$End{section}");
                loop {
                    match t.token()? {
                        Some(x) if x == end => break,
                        Some(_) => {}
                        None => bail!("missing {end} in the Gmsh file"),
                    }
                }
            }
        }
    }
    ensure!(version > 0.0, "missing $MeshFormat");
    mesh.node_sets = sets
        .into_iter()
        .map(|(k, mut v)| {
            v.sort_unstable();
            v.dedup();
            (k, v)
        })
        .collect();
    mesh.validate()?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MSH41: &str = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
2 1 "base"
3 2 "soil"
$EndPhysicalNames
$Entities
0 0 1 1
1 0 0 0 1 1 0 1 1 0
1 0 0 0 1 1 1 1 2 0
$EndEntities
$Nodes
2 8 1 8
2 1 0 4
1
2
3
4
0 0 0
1 0 0
1 1 0
0 1 0
3 1 0 4
5
6
7
8
0 0 1
1 0 1
1 1 1
0 1 1
$EndNodes
$Elements
2 2 1 2
2 1 3 1
1 1 2 3 4
3 1 5 1
2 1 2 3 4 5 6 7 8
$EndElements
"#;

    #[test]
    fn reads_msh41_hex_with_groups() {
        let m = parse(MSH41).unwrap();
        assert_eq!(m.nodes.len(), 8);
        assert_eq!(m.zone_count(), 1);
        assert_eq!(m.zone_type[0], ZoneType::Hex);
        assert_eq!(m.group_names[m.zone_group[0] as usize], "soil");
        assert_eq!(m.node_sets["base"], vec![0, 1, 2, 3]);
    }

    #[test]
    fn reads_msh22_tet() {
        let src = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n$EndNodes\n$Elements\n1\n1 4 2 7 1 1 2 3 4\n$EndElements\n";
        let m = parse(src).unwrap();
        assert_eq!(m.zone_count(), 1);
        assert_eq!(m.zone_type[0], ZoneType::Tet);
        assert_eq!(m.group_names[0], "physical3_7");
    }
}
