//! Reader for the VTU/PVTU result files written by `output`, extracting the
//! outer surface of the zones (optionally clipped or with groups hidden)
//! for 3D viewing. Pieces are processed one at a time and only the data of
//! surface faces is kept, so memory follows the size of the surface, not of
//! the model.

use crate::mesh::ZoneType;
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let key = format!("{name}=\"");
    let i = tag.find(&key)? + key.len();
    let j = tag[i..].find('"')? + i;
    Some(&tag[i..j])
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    F64,
    F32,
    I64,
    I32,
    U8,
}

impl Kind {
    fn size(self) -> usize {
        match self {
            Kind::F64 | Kind::I64 => 8,
            Kind::F32 | Kind::I32 => 4,
            Kind::U8 => 1,
        }
    }
}

/// A data array inside a piece file (not decoded).
#[derive(Clone)]
struct Raw {
    name: String,
    kind: Kind,
    comps: usize,
    /// Byte range of the values in the file.
    start: usize,
    len: usize,
}

impl Raw {
    fn count(&self) -> usize {
        self.len / self.kind.size()
    }

    fn get(&self, bytes: &[u8], i: usize) -> f64 {
        let at = self.start + i * self.kind.size();
        let b = &bytes[at..at + self.kind.size()];
        match self.kind {
            Kind::F64 => f64::from_le_bytes(b.try_into().unwrap()),
            Kind::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
            Kind::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f64,
            Kind::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
            Kind::U8 => b[0] as f64,
        }
    }

    fn get_i64(&self, bytes: &[u8], i: usize) -> i64 {
        let at = self.start + i * self.kind.size();
        let b = &bytes[at..at + self.kind.size()];
        match self.kind {
            Kind::I64 => i64::from_le_bytes(b.try_into().unwrap()),
            Kind::I32 => i32::from_le_bytes(b.try_into().unwrap()) as i64,
            Kind::U8 => b[0] as i64,
            _ => self.get(bytes, i) as i64,
        }
    }
}

struct Piece {
    bytes: Vec<u8>,
    points: Raw,
    conn: Raw,
    offs: Raw,
    types: Raw,
    point_data: Vec<Raw>,
    cell_data: Vec<Raw>,
}

fn read_piece(path: &Path) -> Result<Piece> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let marker = b"<AppendedData encoding=\"raw\">";
    let pos = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .context("no appended data")?;
    let start = pos
        + bytes[pos..]
            .iter()
            .position(|&b| b == b'_')
            .context("bad appended data")?
        + 1;
    let xml = std::str::from_utf8(&bytes[..pos]).context("bad XML header")?;
    ensure!(
        xml.contains("header_type=\"UInt64\""),
        "unsupported VTU header type"
    );
    let mut section = "";
    let (mut points, mut conn, mut offs, mut types) = (None, None, None, None);
    let (mut point_data, mut cell_data) = (Vec::new(), Vec::new());
    for raw in xml.split('<').skip(1) {
        let tag = raw.split('>').next().unwrap_or("");
        for s in ["PointData", "CellData", "Points", "Cells"] {
            if tag.starts_with(s) {
                section = s;
            }
        }
        if !tag.starts_with("DataArray") {
            continue;
        }
        let kind = match attr(tag, "type").unwrap_or("") {
            "Float64" => Kind::F64,
            "Float32" => Kind::F32,
            "Int64" => Kind::I64,
            "Int32" => Kind::I32,
            "UInt8" => Kind::U8,
            t => bail!("unsupported VTU array type {t}"),
        };
        let name = attr(tag, "Name").unwrap_or("").to_string();
        let comps: usize = attr(tag, "NumberOfComponents").unwrap_or("1").parse()?;
        let off: usize = attr(tag, "offset")
            .context("DataArray without offset")?
            .parse()?;
        let at = start + off;
        ensure!(at + 8 <= bytes.len(), "truncated VTU file");
        let len = u64::from_le_bytes(bytes[at..at + 8].try_into()?) as usize;
        ensure!(at + 8 + len <= bytes.len(), "truncated VTU file");
        let a = Raw {
            name: name.clone(),
            kind,
            comps,
            start: at + 8,
            len,
        };
        match (section, name.as_str()) {
            ("Points", _) => points = Some(a),
            ("Cells", "connectivity") => conn = Some(a),
            ("Cells", "offsets") => offs = Some(a),
            ("Cells", "types") => types = Some(a),
            ("PointData", _) => point_data.push(a),
            ("CellData", _) => cell_data.push(a),
            _ => {}
        }
    }
    Ok(Piece {
        points: points.context("no points")?,
        conn: conn.context("no connectivity")?,
        offs: offs.context("no offsets")?,
        types: types.context("no cell types")?,
        point_data,
        cell_data,
        bytes,
    })
}

fn zone_type(vtk: i64) -> Result<ZoneType> {
    Ok(match vtk {
        12 => ZoneType::Hex,
        10 => ZoneType::Tet,
        13 => ZoneType::Wedge,
        14 => ZoneType::Pyramid,
        _ => bail!("unsupported VTK cell type {vtk}"),
    })
}

/// The piece files of a .vtu or .pvtu file.
pub fn pieces(path: &Path) -> Result<Vec<PathBuf>> {
    Ok(if path.extension().is_some_and(|e| e == "pvtu") {
        let text = std::fs::read_to_string(path)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        text.split("<Piece ")
            .skip(1)
            .filter_map(|t| attr(t, "Source"))
            .map(|s| dir.join(s))
            .collect()
    } else {
        vec![path.to_path_buf()]
    })
}

/// Which zones to show.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Filter {
    /// Zone group indices to hide.
    pub hide_groups: Vec<i64>,
    /// Material indices (0 = null) whose zones to hide.
    pub hide_materials: Vec<i64>,
    /// Keep zones whose centroid is below (or, if the flag is set, above)
    /// `value` along axis 0, 1 or 2.
    pub clip: Option<(usize, f64, bool)>,
}

/// A data array on the surface: per surface vertex or per surface cell.
#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub comps: usize,
    pub values: Vec<f64>,
}

/// Outer surface of the shown zones.
#[derive(Debug, Default)]
pub struct Surface {
    /// Zones of the model, and bounding box of all grid points.
    pub total_cells: u64,
    pub bounds: ([f64; 3], [f64; 3]),
    /// Coordinates of the surface vertices.
    pub positions: Vec<[f64; 3]>,
    /// Polygon vertex lists (indices into `positions`), flattened.
    pub face_nodes: Vec<u32>,
    /// Start of each polygon in `face_nodes`, plus the end.
    pub face_offsets: Vec<u32>,
    /// Surface cell of each polygon (index into the cell fields).
    pub face_cell: Vec<u32>,
    pub point_fields: Vec<Field>,
    pub cell_fields: Vec<Field>,
}

/// A face key: sorted global grid-point ids (u64::MAX padding for triangles).
type Key = [u64; 4];

/// A face on the surface of one piece (a surface face of the model unless a
/// face of another piece matches it).
struct Candidate {
    /// Global ids of the face's vertices, in order around the face.
    verts: Vec<u64>,
    /// Global zone id (for ordering) and cell values.
    zone: f64,
    cell: Vec<f64>,
}

/// The faces on the surface of one piece, with the data they need.
struct PieceSurface {
    faces: Vec<(Key, Candidate)>,
    verts: HashMap<u64, Vec<f64>>,
    bounds: ([f64; 3], [f64; 3]),
    cells: u64,
    point_layout: Vec<(String, usize)>,
    cell_layout: Vec<(String, usize)>,
}

fn piece_surface(p: &Path, filter: &Filter) -> Result<PieceSurface> {
    let pc = read_piece(p)?;
    let b = &pc.bytes;
    let ids = pc
        .point_data
        .iter()
        .find(|a| a.name == "gridpoint_id")
        .context("missing gridpoint_id")?;
    let np = pc.points.count() / 3;
    let point = |i: usize| -> [f64; 3] {
        [
            pc.points.get(b, 3 * i),
            pc.points.get(b, 3 * i + 1),
            pc.points.get(b, 3 * i + 2),
        ]
    };
    let mut out = PieceSurface {
        faces: Vec::new(),
        verts: HashMap::new(),
        bounds: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        cells: pc.offs.count() as u64,
        point_layout: Vec::new(),
        cell_layout: pc.cell_data.iter().map(|a| (a.name.clone(), a.comps)).collect(),
    };
    for i in 0..np {
        let q = point(i);
        for a in 0..3 {
            out.bounds.0[a] = out.bounds.0[a].min(q[a]);
            out.bounds.1[a] = out.bounds.1[a].max(q[a]);
        }
    }
    let point_fields: Vec<&Raw> = pc
        .point_data
        .iter()
        .filter(|a| a.name != "gridpoint_id")
        .collect();
    out.point_layout = point_fields.iter().map(|a| (a.name.clone(), a.comps)).collect();
    let group = pc.cell_data.iter().find(|a| a.name == "group");
    let material = pc.cell_data.iter().find(|a| a.name == "material");
    let zone_id = pc.cell_data.iter().find(|a| a.name == "zone_id");
    let ncells = pc.offs.count();
    // All faces of the shown cells, then those that occur once.
    let mut list: Vec<(Key, u32, u8)> = Vec::with_capacity(6 * ncells);
    let mut cell_nodes: Vec<[usize; 8]> = Vec::with_capacity(ncells);
    let mut cell_type: Vec<ZoneType> = Vec::with_capacity(ncells);
    let mut begin = 0usize;
    for c in 0..ncells {
        let end = pc.offs.get_i64(b, c) as usize;
        let zt = zone_type(pc.types.get_i64(b, c))?;
        let mut nodes = [0usize; 8];
        for (k, slot) in nodes.iter_mut().enumerate().take(end - begin) {
            *slot = pc.conn.get_i64(b, begin + k) as usize;
        }
        if zt == ZoneType::Wedge {
            let w = nodes;
            for (k, &from) in [0, 2, 1, 3, 5, 4].iter().enumerate() {
                nodes[k] = w[from];
            }
        }
        begin = end;
        cell_nodes.push(nodes);
        cell_type.push(zt);
        if let Some(g) = group {
            if filter.hide_groups.contains(&g.get_i64(b, c)) {
                continue;
            }
        }
        if let Some(m) = material
            && filter.hide_materials.contains(&m.get_i64(b, c))
        {
            continue;
        }
        if let Some((axis, value, above)) = filter.clip {
            let n = zt.node_count();
            let x = nodes[..n].iter().map(|&i| point(i)[axis]).sum::<f64>() / n as f64;
            if (above && x < value) || (!above && x > value) {
                continue;
            }
        }
        for (fi, f) in zt.faces().iter().enumerate() {
            let mut key = [u64::MAX; 4];
            for (k, &corner) in f.iter().enumerate() {
                key[k] = ids.get_i64(b, nodes[corner]) as u64;
            }
            key.sort_unstable();
            list.push((key, c as u32, fi as u8));
        }
    }
    list.sort_unstable();
    let mut i = 0;
    while i < list.len() {
        let mut j = i + 1;
        while j < list.len() && list[j].0 == list[i].0 {
            j += 1;
        }
        if j == i + 1 {
            let (key, c, fi) = list[i];
            let c = c as usize;
            let f = cell_type[c].faces()[fi as usize];
            let mut fv = Vec::with_capacity(f.len());
            for &k in f.iter() {
                let n = cell_nodes[c][k];
                let gid = ids.get_i64(b, n) as u64;
                fv.push(gid);
                out.verts.entry(gid).or_insert_with(|| {
                    let mut v = point(n).to_vec();
                    for a in &point_fields {
                        v.extend((0..a.comps).map(|q| a.get(b, n * a.comps + q)));
                    }
                    v
                });
            }
            let cell: Vec<f64> = pc
                .cell_data
                .iter()
                .flat_map(|a| (0..a.comps).map(move |q| a.get(b, c * a.comps + q)))
                .collect();
            let zone = zone_id.map_or(c as f64, |z| z.get(b, c));
            out.faces.push((
                key,
                Candidate {
                    verts: fv,
                    zone,
                    cell,
                },
            ));
        }
        i = j;
    }
    Ok(out)
}

/// Outer surface of the zones of a .vtu or .pvtu result file. Pieces are
/// read a few at a time in parallel; faces of a piece's surface that another
/// piece also has are inside the model.
/// All cells of a file of lines or faces (structures, interfaces), each a
/// polygon or line of `Surface` with its cell's index, and all their data.
pub fn elements(path: &Path) -> Result<Surface> {
    let mut out = Surface {
        bounds: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        face_offsets: vec![0],
        ..Default::default()
    };
    for p in pieces(path)? {
        let pc = read_piece(&p)?;
        let b = &pc.bytes;
        let base = out.positions.len() as u32;
        for i in 0..pc.points.count() / 3 {
            let x = [pc.points.get(b, 3 * i), pc.points.get(b, 3 * i + 1), pc.points.get(b, 3 * i + 2)];
            for (a, &v) in x.iter().enumerate() {
                out.bounds.0[a] = out.bounds.0[a].min(v);
                out.bounds.1[a] = out.bounds.1[a].max(v);
            }
            out.positions.push(x);
        }
        let first_cell = out.face_cell.len() as u32;
        let mut begin = 0usize;
        for c in 0..pc.offs.count() {
            let end = pc.offs.get_i64(b, c) as usize;
            for k in begin..end {
                out.face_nodes.push(base + pc.conn.get_i64(b, k) as u32);
            }
            out.face_offsets.push(out.face_nodes.len() as u32);
            out.face_cell.push(first_cell + c as u32);
            begin = end;
        }
        out.total_cells += pc.offs.count() as u64;
        for (arrays, fields) in [(&pc.point_data, &mut out.point_fields), (&pc.cell_data, &mut out.cell_fields)] {
            for a in arrays {
                let values = (0..a.count()).map(|i| a.get(b, i));
                match fields.iter_mut().find(|f| f.name == a.name) {
                    Some(f) => f.values.extend(values),
                    None => fields.push(Field { name: a.name.clone(), comps: a.comps, values: values.collect() }),
                }
            }
        }
    }
    Ok(out)
}

pub fn surface(path: &Path, filter: &Filter) -> Result<Surface> {
    use rayon::prelude::*;
    let mut faces: HashMap<Key, Option<Candidate>> = HashMap::new();
    let mut verts: HashMap<u64, Vec<f64>> = HashMap::new();
    let mut out = Surface {
        bounds: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        ..Default::default()
    };
    let mut point_layout: Vec<(String, usize)> = Vec::new();
    let mut cell_layout: Vec<(String, usize)> = Vec::new();
    let files = pieces(path)?;
    for batch in files.chunks(4) {
        let parts: Vec<PieceSurface> = batch
            .par_iter()
            .map(|p| piece_surface(p, filter))
            .collect::<Result<_>>()?;
        for ps in parts {
            out.total_cells += ps.cells;
            for a in 0..3 {
                out.bounds.0[a] = out.bounds.0[a].min(ps.bounds.0[a]);
                out.bounds.1[a] = out.bounds.1[a].max(ps.bounds.1[a]);
            }
            if point_layout.is_empty() {
                point_layout = ps.point_layout;
                cell_layout = ps.cell_layout;
            }
            for (key, c) in ps.faces {
                match faces.get_mut(&key) {
                    Some(slot) => *slot = None,
                    None => {
                        faces.insert(key, Some(c));
                    }
                }
            }
            for (g, v) in ps.verts {
                verts.entry(g).or_insert(v);
            }
        }
    }
    // Surface faces in zone order, cells and vertices in order of first use.
    let mut kept: Vec<(Key, Candidate)> = faces
        .into_iter()
        .filter_map(|(k, c)| c.map(|c| (k, c)))
        .collect();
    kept.sort_by(|a, b| a.1.zone.total_cmp(&b.1.zone).then(a.0.cmp(&b.0)));
    let mut vindex: HashMap<u64, u32> = HashMap::new();
    let mut vlist: Vec<u64> = Vec::new();
    let mut last_zone = f64::NAN;
    let mut cells: Vec<Vec<f64>> = Vec::new();
    out.face_offsets.push(0);
    for (_, c) in kept {
        if c.zone != last_zone {
            last_zone = c.zone;
            cells.push(c.cell);
        }
        for g in &c.verts {
            let next = vlist.len() as u32;
            let v = *vindex.entry(*g).or_insert_with(|| {
                vlist.push(*g);
                next
            });
            out.face_nodes.push(v);
        }
        out.face_offsets.push(out.face_nodes.len() as u32);
        out.face_cell.push(cells.len() as u32 - 1);
    }
    let mut col = 3;
    out.point_fields = point_layout
        .into_iter()
        .map(|(name, comps)| {
            let values = vlist
                .iter()
                .flat_map(|g| verts[g][col..col + comps].to_vec())
                .collect();
            col += comps;
            Field {
                name,
                comps,
                values,
            }
        })
        .collect();
    out.positions = vlist
        .iter()
        .map(|g| {
            let v = &verts[g];
            [v[0], v[1], v[2]]
        })
        .collect();
    let mut col = 0;
    out.cell_fields = cell_layout
        .into_iter()
        .map(|(name, comps)| {
            let values = cells.iter().flat_map(|c| c[col..col + comps].to_vec()).collect();
            col += comps;
            Field {
                name,
                comps,
                values,
            }
        })
        .collect();
    Ok(out)
}

/// The smallest or largest value of a quantity and where it occurs.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Extreme {
    pub value: f64,
    /// Grid-point position or zone centroid.
    pub at: [f64; 3],
    /// Grid-point or zone id, as in the result file.
    pub id: i64,
}

/// Range of one quantity: a component of a result array, or the magnitude
/// of a vector.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Range {
    pub quantity: String,
    pub min: Extreme,
    pub max: Extreme,
}

/// The values of the grid point or zone nearest to a given point.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Probe {
    pub id: i64,
    pub at: [f64; 3],
    pub distance: f64,
    pub values: std::collections::BTreeMap<String, Vec<f64>>,
}

/// Summary of a result file.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Statistics {
    pub zones: u64,
    pub bounds: ([f64; 3], [f64; 3]),
    /// Over the grid points of the zones.
    pub gridpoint_ranges: Vec<Range>,
    pub zone_ranges: Vec<Range>,
    /// Number of zones for each value of the integer zone arrays (group,
    /// material, state).
    pub zone_counts: std::collections::BTreeMap<String, std::collections::BTreeMap<i64, u64>>,
    pub nearest_gridpoint: Option<Probe>,
    pub nearest_zone: Option<Probe>,
}

fn is_float(a: &Raw) -> bool {
    matches!(a.kind, Kind::F64 | Kind::F32)
}

/// Names of the quantities of an array, see [`quantities`].
fn quantity_names(a: &Raw) -> Vec<String> {
    let n = &a.name;
    let suffix: &[&str] = match (n.as_str(), a.comps) {
        ("principal_stress", 3) => &["minimum", "intermediate", "maximum"],
        (_, 3) => &["x", "y", "z", "magnitude"],
        (_, 6) => &["xx", "yy", "zz", "xy", "yz", "zx"],
        (_, 1) => return vec![n.clone()],
        _ => return (0..a.comps).map(|c| format!("{n}.{c}")).collect(),
    };
    suffix.iter().map(|s| format!("{n}.{s}")).collect()
}

/// The components of item `i` of an array, and the magnitude of vectors.
fn quantities(a: &Raw, b: &[u8], i: usize, out: &mut Vec<f64>) {
    let start = out.len();
    for c in 0..a.comps {
        out.push(a.get(b, a.comps * i + c));
    }
    if a.comps == 3 && a.name != "principal_stress" {
        let m = out[start..].iter().map(|v| v * v).sum::<f64>().sqrt();
        out.push(m);
    }
}

/// Ranges of a list of quantities while scanning items.
struct Ranges(Vec<Option<(Extreme, Extreme)>>);

impl Ranges {
    fn add(&mut self, k: usize, e: Extreme) {
        if e.value.is_nan() {
            return;
        }
        match &mut self.0[k] {
            None => self.0[k] = Some((e.clone(), e)),
            Some((lo, hi)) => {
                if (e.value, e.id) < (lo.value, lo.id) {
                    *lo = e.clone();
                }
                if e.value > hi.value || (e.value == hi.value && e.id < hi.id) {
                    *hi = e;
                }
            }
        }
    }

    fn merge(&mut self, other: Ranges) {
        for (k, r) in other.0.into_iter().enumerate() {
            if let Some((lo, hi)) = r {
                self.add(k, lo);
                self.add(k, hi);
            }
        }
    }

    fn named(self, names: &[String]) -> Vec<Range> {
        names
            .iter()
            .zip(self.0)
            .filter_map(|(n, r)| {
                r.map(|(min, max)| Range {
                    quantity: n.clone(),
                    min,
                    max,
                })
            })
            .collect()
    }
}

fn closer(slot: &mut Option<Probe>, p: Option<Probe>) {
    if let Some(p) = p
        && slot
            .as_ref()
            .is_none_or(|s| (p.distance, p.id) < (s.distance, s.id))
    {
        *slot = Some(p);
    }
}

struct PieceStatistics {
    zones: u64,
    bounds: ([f64; 3], [f64; 3]),
    point_names: Vec<String>,
    zone_names: Vec<String>,
    point: Ranges,
    zone: Ranges,
    counts: std::collections::BTreeMap<String, std::collections::BTreeMap<i64, u64>>,
    near_point: Option<Probe>,
    near_zone: Option<Probe>,
}

fn piece_statistics(p: &Path, probe: Option<[f64; 3]>) -> Result<PieceStatistics> {
    let pc = read_piece(p)?;
    let b = &pc.bytes;
    let np = pc.points.count() / 3;
    let nc = pc.offs.count();
    let point = |i: usize| -> [f64; 3] {
        [
            pc.points.get(b, 3 * i),
            pc.points.get(b, 3 * i + 1),
            pc.points.get(b, 3 * i + 2),
        ]
    };
    let ids = pc
        .point_data
        .iter()
        .find(|a| a.name == "gridpoint_id")
        .context("missing gridpoint_id")?;
    let zids = pc
        .cell_data
        .iter()
        .find(|a| a.name == "zone_id")
        .context("missing zone_id")?;
    // Grid points of the zones, and zone centroids.
    let mut used = vec![false; np];
    let mut centroids = Vec::with_capacity(nc);
    let mut start = 0;
    for c in 0..nc {
        let end = pc.offs.get_i64(b, c) as usize;
        ensure!(end > start && end <= pc.conn.count(), "bad cell offsets");
        let mut s = [0.0; 3];
        for k in start..end {
            let n = pc.conn.get_i64(b, k) as usize;
            ensure!(n < np, "bad connectivity");
            used[n] = true;
            let q = point(n);
            for a in 0..3 {
                s[a] += q[a];
            }
        }
        centroids.push(s.map(|v| v / (end - start) as f64));
        start = end;
    }
    let pf: Vec<&Raw> = pc.point_data.iter().filter(|a| is_float(a)).collect();
    let zf: Vec<&Raw> = pc.cell_data.iter().filter(|a| is_float(a)).collect();
    let point_names: Vec<String> = pf.iter().flat_map(|a| quantity_names(a)).collect();
    let zone_names: Vec<String> = zf.iter().flat_map(|a| quantity_names(a)).collect();
    let mut out = PieceStatistics {
        zones: nc as u64,
        bounds: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        point: Ranges(vec![None; point_names.len()]),
        zone: Ranges(vec![None; zone_names.len()]),
        point_names,
        zone_names,
        counts: Default::default(),
        near_point: None,
        near_zone: None,
    };
    let dist2 = |q: [f64; 3], r: [f64; 3]| (0..3).map(|a| (q[a] - r[a]).powi(2)).sum::<f64>();
    let mut best_point: Option<(f64, i64, usize)> = None;
    let mut buf = Vec::new();
    for i in (0..np).filter(|&i| used[i]) {
        let at = point(i);
        let id = ids.get_i64(b, i);
        for a in 0..3 {
            out.bounds.0[a] = out.bounds.0[a].min(at[a]);
            out.bounds.1[a] = out.bounds.1[a].max(at[a]);
        }
        buf.clear();
        for a in &pf {
            quantities(a, b, i, &mut buf);
        }
        for (k, &value) in buf.iter().enumerate() {
            out.point.add(k, Extreme { value, at, id });
        }
        if let Some(q) = probe {
            let d = dist2(q, at);
            if best_point.is_none_or(|(bd, bid, _)| (d, id) < (bd, bid)) {
                best_point = Some((d, id, i));
            }
        }
    }
    let counted: Vec<&Raw> = pc
        .cell_data
        .iter()
        .filter(|a| !is_float(a) && a.comps == 1 && a.name != "zone_id")
        .collect();
    let mut best_zone: Option<(f64, i64, usize)> = None;
    for (c, &at) in centroids.iter().enumerate() {
        let id = zids.get_i64(b, c);
        buf.clear();
        for a in &zf {
            quantities(a, b, c, &mut buf);
        }
        for (k, &value) in buf.iter().enumerate() {
            out.zone.add(k, Extreme { value, at, id });
        }
        for a in &counted {
            *out
                .counts
                .entry(a.name.clone())
                .or_default()
                .entry(a.get_i64(b, c))
                .or_default() += 1;
        }
        if let Some(q) = probe {
            let d = dist2(q, at);
            if best_zone.is_none_or(|(bd, bid, _)| (d, id) < (bd, bid)) {
                best_zone = Some((d, id, c));
            }
        }
    }
    let values = |arrays: &[Raw], i: usize| {
        arrays
            .iter()
            .filter(|a| !a.name.ends_with("_id"))
            .map(|a| (a.name.clone(), (0..a.comps).map(|c| a.get(b, a.comps * i + c)).collect()))
            .collect()
    };
    out.near_point = best_point.map(|(d, id, i)| Probe {
        id,
        at: point(i),
        distance: d.sqrt(),
        values: values(&pc.point_data, i),
    });
    out.near_zone = best_zone.map(|(d, id, c)| Probe {
        id,
        at: centroids[c],
        distance: d.sqrt(),
        values: values(&pc.cell_data, c),
    });
    Ok(out)
}

/// Ranges of all result quantities of a .vtu or .pvtu file, with the
/// positions where the extremes occur, zone counts per group, material and
/// state, and optionally the values nearest to a point. Pieces are read a
/// few at a time in parallel.
pub fn statistics(path: &Path, probe: Option<[f64; 3]>) -> Result<Statistics> {
    use rayon::prelude::*;
    let mut total: Option<PieceStatistics> = None;
    for batch in pieces(path)?.chunks(4) {
        let parts: Vec<PieceStatistics> = batch
            .par_iter()
            .map(|p| piece_statistics(p, probe))
            .collect::<Result<_>>()?;
        for ps in parts {
            let Some(t) = total.as_mut() else {
                total = Some(ps);
                continue;
            };
            ensure!(
                t.point_names == ps.point_names && t.zone_names == ps.zone_names,
                "the pieces of {} have different arrays",
                path.display()
            );
            t.zones += ps.zones;
            for a in 0..3 {
                t.bounds.0[a] = t.bounds.0[a].min(ps.bounds.0[a]);
                t.bounds.1[a] = t.bounds.1[a].max(ps.bounds.1[a]);
            }
            t.point.merge(ps.point);
            t.zone.merge(ps.zone);
            for (name, m) in ps.counts {
                let e = t.counts.entry(name).or_default();
                for (v, n) in m {
                    *e.entry(v).or_default() += n;
                }
            }
            closer(&mut t.near_point, ps.near_point);
            closer(&mut t.near_zone, ps.near_zone);
        }
    }
    let t = total.context("no pieces")?;
    Ok(Statistics {
        zones: t.zones,
        bounds: t.bounds,
        gridpoint_ranges: t.point.named(&t.point_names),
        zone_ranges: t.zone.named(&t.zone_names),
        zone_counts: t.counts,
        nearest_gridpoint: t.near_point,
        nearest_zone: t.near_zone,
    })
}
