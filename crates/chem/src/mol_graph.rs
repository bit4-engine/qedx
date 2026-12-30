use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::formula::ChemError;
use crate::periodic::element_by_z;

const MAX_MOL_ATOMS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChiralTag {
    None,
    Ccw, // `@`
    Cw,  // `@@`
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondDir {
    None,
    Up,   // `/` (going u -> v)
    Down, // `\` (going u -> v)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MolAtom {
    pub z: u8,
    pub charge: i8,
    pub aromatic: bool,
    pub explicit_h: Option<u8>,
    pub chiral: ChiralTag,
    /// Neighbor atom indices in SMILES declaration order (using `usize::MAX` for implicit H).
    pub smiles_neighbors: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MolBond {
    pub u: usize,
    pub v: usize,
    /// `1` = single, `2` = double, `3` = triple, `4` = aromatic.
    pub order: u8,
    pub stereo: BondDir,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MolGraph {
    pub atoms: Vec<MolAtom>,
    pub bonds: Vec<MolBond>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmilesReactionResult {
    pub product_smiles: String,
    pub hill_formula: String,
    pub reaction_type: &'static str,
}

fn flip_dir(d: BondDir) -> BondDir {
    match d {
        BondDir::Up => BondDir::Down,
        BondDir::Down => BondDir::Up,
        BondDir::None => BondDir::None,
    }
}

fn atom_z_from_sym(sym: &str) -> Option<(u8, bool)> {
    match sym {
        "b" => Some((5, true)),
        "c" => Some((6, true)),
        "n" => Some((7, true)),
        "o" => Some((8, true)),
        "p" => Some((15, true)),
        "s" => Some((16, true)),
        "H" => Some((1, false)),
        "B" => Some((5, false)),
        "C" => Some((6, false)),
        "N" => Some((7, false)),
        "O" => Some((8, false)),
        "F" => Some((9, false)),
        "P" => Some((15, false)),
        "S" => Some((16, false)),
        "Cl" => Some((17, false)),
        "Br" => Some((35, false)),
        "I" => Some((53, false)),
        _ => crate::periodic::element_by_symbol(sym).map(|e| (e.z, false)),
    }
}

fn parse_bracket(inside: &str) -> Result<MolAtom, ChemError> {
    let b = inside.as_bytes();
    let mut i = 0usize;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i >= b.len() || !b[i].is_ascii_alphabetic() {
        return Err(ChemError::ParseError(String::from("missing element in bracket atom")));
    }
    let sym_start = i;
    i += 1;
    if i < b.len() && b[i].is_ascii_lowercase() {
        i += 1;
    }
    let sym = core::str::from_utf8(&b[sym_start..i])
        .map_err(|_| ChemError::ParseError(String::from("invalid UTF-8 in bracket atom")))?;
    let (z, aromatic) = atom_z_from_sym(sym).ok_or_else(|| ChemError::UnknownElement(String::from(sym)))?;

    let mut chiral = ChiralTag::None;
    if i < b.len() && b[i] == b'@' {
        if i + 1 < b.len() && b[i + 1] == b'@' {
            chiral = ChiralTag::Cw;
            i += 2;
        } else {
            chiral = ChiralTag::Ccw;
            i += 1;
        }
    }

    let mut explicit_h: Option<u8> = Some(0);
    if i < b.len() && b[i] == b'H' {
        i += 1;
        let mut num = 0u8;
        let mut has_d = false;
        while i < b.len() && b[i].is_ascii_digit() {
            has_d = true;
            num = num.saturating_mul(10).saturating_add(b[i] - b'0');
            i += 1;
        }
        explicit_h = Some(if has_d { num } else { 1 });
    }

    let mut charge: i8 = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        let sign: i8 = if b[i] == b'+' { 1 } else { -1 };
        i += 1;
        let mut mag = 0i8;
        let mut has_d = false;
        while i < b.len() && b[i].is_ascii_digit() {
            has_d = true;
            mag = mag.saturating_mul(10).saturating_add((b[i] - b'0') as i8);
            i += 1;
        }
        if has_d {
            charge = sign * mag;
        } else {
            let mut cnt = 1i8;
            while i < b.len() && ((sign > 0 && b[i] == b'+') || (sign < 0 && b[i] == b'-')) {
                cnt += 1;
                i += 1;
            }
            charge = sign * cnt;
        }
    }

    Ok(MolAtom {
        z,
        charge,
        aromatic,
        explicit_h,
        chiral,
        smiles_neighbors: Vec::new(),
    })
}

impl MolGraph {
    pub fn from_smiles(smiles: &str) -> Result<Self, ChemError> {
        let bytes = smiles.trim().as_bytes();
        if bytes.is_empty() {
            return Err(ChemError::ParseError(String::from("empty SMILES string")));
        }
        let mut atoms: Vec<MolAtom> = Vec::new();
        let mut bonds: Vec<MolBond> = Vec::new();
        let mut stack: Vec<Option<usize>> = Vec::new();
        let mut prev: Option<usize> = None;
        let mut pending_order: Option<u8> = None;
        let mut pending_dir: BondDir = BondDir::None;
        let mut rings: Vec<(u16, usize, Option<u8>, BondDir)> = Vec::new();

        let mut i = 0usize;
        while i < bytes.len() {
            let c = bytes[i];
            match c {
                b'-' => {
                    pending_order = Some(1);
                    pending_dir = BondDir::None;
                    i += 1;
                }
                b'/' => {
                    pending_order = Some(1);
                    pending_dir = BondDir::Up;
                    i += 1;
                }
                b'\\' => {
                    pending_order = Some(1);
                    pending_dir = BondDir::Down;
                    i += 1;
                }
                b'=' => {
                    pending_order = Some(2);
                    pending_dir = BondDir::None;
                    i += 1;
                }
                b'#' => {
                    pending_order = Some(3);
                    pending_dir = BondDir::None;
                    i += 1;
                }
                b':' => {
                    pending_order = Some(4);
                    pending_dir = BondDir::None;
                    i += 1;
                }
                b'.' => {
                    prev = None;
                    pending_order = None;
                    pending_dir = BondDir::None;
                    i += 1;
                }
                b'(' => {
                    stack.push(prev);
                    i += 1;
                }
                b')' => {
                    prev = stack
                        .pop()
                        .ok_or_else(|| ChemError::ParseError(String::from("unmatched ')'")))?;
                    pending_order = None;
                    pending_dir = BondDir::None;
                    i += 1;
                }
                b'%' | b'0'..=b'9' => {
                    let cur = prev.ok_or_else(|| {
                        ChemError::ParseError(String::from("ring digit without preceding atom"))
                    })?;
                    let rn: u16 = if c == b'%' {
                        if i + 2 >= bytes.len()
                            || !bytes[i + 1].is_ascii_digit()
                            || !bytes[i + 2].is_ascii_digit()
                        {
                            return Err(ChemError::ParseError(String::from("invalid %dd ring")));
                        }
                        let v = u16::from(bytes[i + 1] - b'0') * 10 + u16::from(bytes[i + 2] - b'0');
                        i += 3;
                        v
                    } else {
                        let v = u16::from(c - b'0');
                        i += 1;
                        v
                    };
                    if let Some(pos) = rings.iter().position(|&(k, _, _, _)| k == rn) {
                        let (_, open_idx, open_ord, open_dir) = rings.remove(pos);
                        let default_ord = if atoms[cur].aromatic && atoms[open_idx].aromatic {
                            4
                        } else {
                            1
                        };
                        let order = pending_order.or(open_ord).unwrap_or(default_ord);
                        let stereo = if pending_dir != BondDir::None {
                            flip_dir(pending_dir)
                        } else {
                            open_dir
                        };
                        bonds.push(MolBond {
                            u: open_idx,
                            v: cur,
                            order,
                            stereo,
                        });
                        atoms[open_idx].smiles_neighbors.push(cur);
                        atoms[cur].smiles_neighbors.push(open_idx);
                    } else {
                        rings.push((rn, cur, pending_order, pending_dir));
                    }
                    pending_order = None;
                    pending_dir = BondDir::None;
                }
                _ => {
                    if atoms.len() >= MAX_MOL_ATOMS {
                        return Err(ChemError::ParseError(String::from(
                            "SMILES exceeds max atom limit 128",
                        )));
                    }
                    let atom = if c == b'[' {
                        i += 1;
                        let close = bytes[i..]
                            .iter()
                            .position(|&x| x == b']')
                            .ok_or_else(|| ChemError::ParseError(String::from("unclosed '['")))?;
                        let inside = core::str::from_utf8(&bytes[i..i + close])
                            .map_err(|_| ChemError::ParseError(String::from("invalid UTF-8")))?;
                        i += close + 1;
                        let mut a = parse_bracket(inside)?;
                        if a.chiral != ChiralTag::None && a.explicit_h == Some(1) && prev.is_some() {
                            // Bracket H comes immediately after incoming bond neighbor in OpenSMILES order
                        }
                        if a.explicit_h == Some(1) && prev.is_none() {
                            a.smiles_neighbors.push(usize::MAX);
                        }
                        a
                    } else {
                        let two_char = if i + 1 < bytes.len() {
                            match &bytes[i..i + 2] {
                                b"Cl" => Some(("Cl", 2)),
                                b"Br" => Some(("Br", 2)),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let (sym, step) = if let Some((s, len)) = two_char {
                            (s, len)
                        } else {
                            let s = core::str::from_utf8(&bytes[i..i + 1])
                                .map_err(|_| ChemError::ParseError(String::from("invalid char")))?;
                            (s, 1)
                        };
                        i += step;
                        let (z, arom) = atom_z_from_sym(sym)
                            .ok_or_else(|| ChemError::UnknownElement(String::from(sym)))?;
                        MolAtom {
                            z,
                            charge: 0,
                            aromatic: arom,
                            explicit_h: None,
                            chiral: ChiralTag::None,
                            smiles_neighbors: Vec::new(),
                        }
                    };
                    let idx = atoms.len();
                    let cur_arom = atom.aromatic;
                    let has_br_h_after_prev = atom.explicit_h == Some(1) && prev.is_some();
                    atoms.push(atom);
                    if let Some(p) = prev {
                        let default_ord = if cur_arom && atoms[p].aromatic { 4 } else { 1 };
                        let order = pending_order.unwrap_or(default_ord);
                        bonds.push(MolBond {
                            u: p,
                            v: idx,
                            order,
                            stereo: pending_dir,
                        });
                        atoms[p].smiles_neighbors.push(idx);
                        atoms[idx].smiles_neighbors.push(p);
                        if has_br_h_after_prev && atoms[idx].chiral != ChiralTag::None {
                            atoms[idx].smiles_neighbors.push(usize::MAX);
                        }
                    }
                    pending_order = None;
                    pending_dir = BondDir::None;
                    prev = Some(idx);
                }
            }
        }

        if !rings.is_empty() {
            return Err(ChemError::ParseError(String::from("unclosed ring in SMILES")));
        }
        let g = Self { atoms, bonds };
        for i in 0..g.atoms.len() {
            let mut half_sum = 0u32;
            for b in &g.bonds {
                if b.u == i || b.v == i {
                    half_sum += match b.order {
                        1 => 2,
                        2 => 4,
                        3 => 6,
                        4 => 3,
                        o => 2 * u32::from(o),
                    };
                }
            }
            let a = &g.atoms[i];
            let bracketed = a.explicit_h.is_some() || a.charge != 0 || a.chiral != ChiralTag::None;
            crate::v06::check_atom_valence(
                a.z,
                i32::from(a.charge),
                half_sum,
                a.explicit_h.map(u32::from),
                bracketed,
            )?;
        }
        Ok(g)
    }

    pub fn neighbors(&self, idx: usize) -> Vec<(usize, u8, BondDir)> {
        let mut out = Vec::new();
        for b in &self.bonds {
            if b.u == idx {
                out.push((b.v, b.order, b.stereo));
            } else if b.v == idx {
                out.push((b.u, b.order, flip_dir(b.stereo)));
            }
        }
        out
    }

    pub fn implicit_h(&self, idx: usize) -> u8 {
        let a = &self.atoms[idx];
        if let Some(eh) = a.explicit_h {
            return eh;
        }
        let mut half_sum = 0u32;
        for b in &self.bonds {
            if b.u == idx || b.v == idx {
                half_sum += match b.order {
                    1 => 2,
                    2 => 4,
                    3 => 6,
                    4 => 3,
                    _ => 2,
                };
            }
        }
        let val_halfs: &[u32] = match a.z {
            5 => &[6],
            6 => &[8],
            7 => &[6],
            8 => &[4],
            15 => &[6, 10],
            16 => &[4, 8, 12],
            9 | 17 | 35 | 53 => &[2],
            _ => return 0,
        };
        let target = val_halfs
            .iter()
            .copied()
            .find(|&v| v >= half_sum)
            .unwrap_or(*val_halfs.last().unwrap_or(&0));
        (target.saturating_sub(half_sum) / 2) as u8
    }

    pub fn hill_formula(&self) -> String {
        let mut counts: BTreeMap<u8, u32> = BTreeMap::new();
        for (idx, a) in self.atoms.iter().enumerate() {
            *counts.entry(a.z).or_insert(0) += 1;
            let h = u32::from(self.implicit_h(idx));
            if h > 0 {
                *counts.entry(1).or_insert(0) += h;
            }
        }
        let mut out = String::new();
        if let Some(&c) = counts.get(&6) {
            out.push('C');
            if c > 1 {
                out.push_str(&format!("{c}"));
            }
        }
        if let Some(&h) = counts.get(&1) {
            out.push('H');
            if h > 1 {
                out.push_str(&format!("{h}"));
            }
        }
        let mut others: Vec<(&'static str, u32)> = Vec::new();
        for (&z, &cnt) in &counts {
            if z == 6 || z == 1 {
                continue;
            }
            if let Some(el) = element_by_z(z) {
                others.push((el.symbol, cnt));
            }
        }
        others.sort_by_key(|&(sym, _)| sym);
        for (sym, cnt) in others {
            out.push_str(sym);
            if cnt > 1 {
                out.push_str(&format!("{cnt}"));
            }
        }
        out
    }

    fn format_atom(&self, idx: usize) -> String {
        let a = &self.atoms[idx];
        let sym = if a.aromatic {
            match a.z {
                5 => "b",
                6 => "c",
                7 => "n",
                8 => "o",
                15 => "p",
                16 => "s",
                _ => element_by_z(a.z).map_or("?", |e| e.symbol),
            }
        } else {
            element_by_z(a.z).map_or("?", |e| e.symbol)
        };
        if a.charge != 0 || a.chiral != ChiralTag::None || a.explicit_h.is_some() {
            let mut s = String::from("[");
            s.push_str(sym);
            match a.chiral {
                ChiralTag::Ccw => s.push('@'),
                ChiralTag::Cw => s.push_str("@@"),
                ChiralTag::None => {}
            }
            if let Some(h) = a.explicit_h {
                if h == 1 {
                    s.push('H');
                } else if h > 1 {
                    s.push_str(&format!("H{h}"));
                }
            }
            if a.charge > 0 {
                s.push('+');
                if a.charge > 1 {
                    s.push_str(&format!("{}", a.charge));
                }
            } else if a.charge < 0 {
                s.push('-');
                if a.charge < -1 {
                    s.push_str(&format!("{}", -a.charge));
                }
            }
            s.push(']');
            s
        } else {
            String::from(sym)
        }
    }

    /// Deterministic two-pass DFS SMILES emitter supporting branches and matching
    /// opening/closing ring digits (e.g. `Cc1ccc(Br)cc1`).
    pub fn to_smiles(&self) -> String {
        if self.atoms.is_empty() {
            return String::new();
        }
        let n = self.atoms.len();
        let mut visited1 = vec![false; n];
        let mut tree_children: Vec<Vec<(usize, u8, BondDir)>> = vec![Vec::new(); n];
        let mut ring_marks: Vec<Vec<(u8, u8, BondDir, usize)>> = vec![Vec::new(); n];
        let mut seen_back: Vec<(usize, usize)> = Vec::new();
        let mut next_ring = 1u8;
        let mut roots = Vec::new();

        for start in 0..n {
            if visited1[start] {
                continue;
            }
            roots.push(start);
            self.dfs_plan_smiles(
                start,
                usize::MAX,
                &mut visited1,
                &mut tree_children,
                &mut ring_marks,
                &mut seen_back,
                &mut next_ring,
            );
        }

        let mut out = String::new();
        for (ri, &root) in roots.iter().enumerate() {
            if ri > 0 {
                out.push('.');
            }
            self.dfs_emit_smiles(root, &tree_children, &ring_marks, &mut out);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_plan_smiles(
        &self,
        u: usize,
        parent: usize,
        visited: &mut [bool],
        tree_children: &mut [Vec<(usize, u8, BondDir)>],
        ring_marks: &mut [Vec<(u8, u8, BondDir, usize)>],
        seen_back: &mut Vec<(usize, usize)>,
        next_ring: &mut u8,
    ) {
        visited[u] = true;
        let mut nbrs = self.neighbors(u);
        nbrs.sort_by_key(|&(v, ord, _)| (ord, v));

        for &(v, ord, dir) in &nbrs {
            if v == parent {
                continue;
            }
            if visited[v] {
                let key = (u.min(v), u.max(v));
                if !seen_back.contains(&key) {
                    seen_back.push(key);
                    let rn = *next_ring;
                    *next_ring = next_ring.saturating_add(1);
                    // Attach matching ring closure digit to BOTH opening atom `v` and closing atom `u`
                    ring_marks[v].push((rn, ord, flip_dir(dir), u));
                    ring_marks[u].push((rn, ord, dir, v));
                }
            } else {
                tree_children[u].push((v, ord, dir));
                self.dfs_plan_smiles(
                    v,
                    u,
                    visited,
                    tree_children,
                    ring_marks,
                    seen_back,
                    next_ring,
                );
            }
        }
    }

    fn dfs_emit_smiles(
        &self,
        u: usize,
        tree_children: &[Vec<(usize, u8, BondDir)>],
        ring_marks: &[Vec<(u8, u8, BondDir, usize)>],
        out: &mut String,
    ) {
        out.push_str(&self.format_atom(u));
        for &(rn, ord, dir, peer) in &ring_marks[u] {
            out.push_str(bond_sym(ord, dir, self.atoms[u].aromatic && self.atoms[peer].aromatic));
            if rn >= 10 {
                out.push('%');
            }
            out.push_str(&format!("{rn}"));
        }
        let children = &tree_children[u];
        for (idx, &(v, ord, dir)) in children.iter().enumerate() {
            let is_branch = idx + 1 < children.len();
            if is_branch {
                out.push('(');
            }
            out.push_str(bond_sym(ord, dir, self.atoms[u].aromatic && self.atoms[v].aromatic));
            self.dfs_emit_smiles(v, tree_children, ring_marks, out);
            if is_branch {
                out.push(')');
            }
        }
    }

    fn set_bond_order(&mut self, u: usize, v: usize, new_order: u8) {
        for b in &mut self.bonds {
            if (b.u == u && b.v == v) || (b.u == v && b.v == u) {
                b.order = new_order;
                b.stereo = BondDir::None;
                return;
            }
        }
    }

    fn add_atom(&mut self, z: u8, charge: i8) -> usize {
        let idx = self.atoms.len();
        self.atoms.push(MolAtom {
            z,
            charge,
            aromatic: false,
            explicit_h: None,
            chiral: ChiralTag::None,
            smiles_neighbors: Vec::new(),
        });
        idx
    }

    fn add_bond(&mut self, u: usize, v: usize, order: u8) {
        self.bonds.push(MolBond {
            u,
            v,
            order,
            stereo: BondDir::None,
        });
    }
}

fn bond_sym(order: u8, dir: BondDir, both_arom: bool) -> &'static str {
    match order {
        2 => "=",
        3 => "#",
        4 => "",
        1 if dir == BondDir::Up => "/",
        1 if dir == BondDir::Down => "\\",
        _ => {
            if both_arom {
                "-"
            } else {
                ""
            }
        }
    }
}

/// Computes a deterministic CIP priority vector for substituent `start_nbr` attached to `root`.
/// Higher returned vector means higher CIP priority (comparing sphere-by-sphere so `N` beats `COOH`!).
fn cip_priority_key(g: &MolGraph, root: usize, start_nbr: usize, depth: usize) -> Vec<u8> {
    if start_nbr == usize::MAX {
        return vec![1];
    }
    let mut key = Vec::new();
    // Each frontier entry is `(atom_z, optional_graph_node_and_prev)` so phantom duplicate atoms
    // and implicit hydrogens are compared in the SAME sphere as real children, strictly AFTER parent.
    let mut frontier: Vec<(u8, Option<(usize, usize)>)> = vec![(g.atoms[start_nbr].z, Some((start_nbr, root)))];
    for _ in 0..depth {
        if frontier.is_empty() {
            break;
        }
        let mut sphere_zs: Vec<u8> = frontier.iter().map(|&(z, _)| z).collect();
        sphere_zs.sort_unstable_by(|a, b| b.cmp(a));
        key.extend(sphere_zs);

        let mut next_frontier = Vec::new();
        for (_, node_opt) in frontier {
            let Some((curr, prev)) = node_opt else {
                continue;
            };
            let nbrs = g.neighbors(curr);
            for (nv, ord, _) in nbrs {
                if nv == prev {
                    continue;
                }
                let nz = g.atoms[nv].z;
                next_frontier.push((nz, Some((nv, curr))));
                // Phantom duplicate atoms for double/triple bonds belong to the next sphere
                if ord == 2 {
                    next_frontier.push((nz, None));
                } else if ord == 3 {
                    next_frontier.push((nz, None));
                    next_frontier.push((nz, None));
                }
            }
            let h_cnt = g.implicit_h(curr);
            for _ in 0..h_cnt {
                next_frontier.push((1, None));
            }
        }
        frontier = next_frontier;
    }
    key
}

/// Assigns exact CIP `R`/`S` stereochemical descriptors for tetrahedral centers annotated
/// with `@`/`@@` in SMILES.
pub fn cip_rs_centers(g: &MolGraph) -> Vec<(usize, &'static str)> {
    let mut out = Vec::new();
    for (idx, atom) in g.atoms.iter().enumerate() {
        if atom.chiral == ChiralTag::None {
            continue;
        }
        let mut nbrs = atom.smiles_neighbors.clone();
        if nbrs.len() == 3 && atom.explicit_h == Some(1) {
            nbrs.push(usize::MAX);
        }
        if nbrs.len() != 4 {
            continue;
        }
        let keys: Vec<Vec<u8>> = nbrs
            .iter()
            .map(|&n| cip_priority_key(g, idx, n, 4))
            .collect();
        // Ensure all 4 priorities are strictly distinct
        let mut sorted_idx = [0usize, 1, 2, 3];
        sorted_idx.sort_by(|&i, &j| keys[j].cmp(&keys[i]));
        if keys[sorted_idx[0]] == keys[sorted_idx[1]]
            || keys[sorted_idx[1]] == keys[sorted_idx[2]]
            || keys[sorted_idx[2]] == keys[sorted_idx[3]]
        {
            continue;
        }
        // Rank 0 = highest priority, 3 = lowest priority
        let mut ranks = [0usize; 4];
        for (rank, &orig_pos) in sorted_idx.iter().enumerate() {
            ranks[orig_pos] = rank;
        }
        let mut inv = 0usize;
        for i in 0..4 {
            for j in (i + 1)..4 {
                if ranks[i] > ranks[j] {
                    inv += 1;
                }
            }
        }
        // Verified against OpenSMILES geometry:
        // L-alanine N[C@@H](C)C(=O)O -> [0,3,2,1] inv=3 (odd), Cw=true -> S
        let is_r = (!inv.is_multiple_of(2)) ^ (atom.chiral == ChiralTag::Cw);
        out.push((idx, if is_r { "R" } else { "S" }));
    }
    out
}

/// Assigns exact CIP `E`/`Z` descriptors for stereo-annotated `C=C` double bonds (`/` and `\`).
pub fn cip_ez_alkenes(g: &MolGraph) -> Vec<(usize, usize, &'static str)> {
    let mut out = Vec::new();
    for b in &g.bonds {
        if b.order != 2 || g.atoms[b.u].z != 6 || g.atoms[b.v].z != 6 {
            continue;
        }
        let u = b.u;
        let v = b.v;
        let u_subs: Vec<(usize, BondDir)> = g
            .neighbors(u)
            .into_iter()
            .filter(|&(n, ord, _)| n != v && ord == 1)
            .map(|(n, _, d)| (n, d))
            .collect();
        let v_subs: Vec<(usize, BondDir)> = g
            .neighbors(v)
            .into_iter()
            .filter(|&(n, ord, _)| n != u && ord == 1)
            .map(|(n, _, d)| (n, d))
            .collect();
        if u_subs.is_empty() || v_subs.is_empty() || u_subs.len() > 2 || v_subs.len() > 2 {
            continue;
        }
        let u_side = match resolve_alkene_high_side(g, u, &u_subs) {
            Some(s) => s,
            None => continue,
        };
        let v_side = match resolve_alkene_high_side(g, v, &v_subs) {
            Some(s) => s,
            None => continue,
        };
        out.push((u, v, if u_side == v_side { "Z" } else { "E" }));
    }
    out
}

/// Returns `+1` if highest-priority substituent on alkene carbon `c` is "up", `-1` if "down".
fn resolve_alkene_high_side(g: &MolGraph, c: usize, subs: &[(usize, BondDir)]) -> Option<i8> {
    let mut explicit: Vec<(usize, i8)> = Vec::new();
    for &(n, dir) in subs {
        // Bond direction `dir` is oriented `c -> n`: Up (`/`) means `n` is ABOVE `c` (+1),
        // Down (`\`) means `n` is BELOW `c` (-1).
        match dir {
            BondDir::Up => explicit.push((n, 1)),
            BondDir::Down => explicit.push((n, -1)),
            BondDir::None => {}
        }
    }
    if explicit.is_empty() {
        return None;
    }
    // Include implicit H if only 1 heavy substituent is attached
    let mut candidates: Vec<(usize, Vec<u8>)> = subs
        .iter()
        .map(|&(n, _)| (n, cip_priority_key(g, c, n, 4)))
        .collect();
    if candidates.len() == 1 && g.implicit_h(c) >= 1 {
        candidates.push((usize::MAX, vec![1]));
    }
    if candidates.len() != 2 || candidates[0].1 == candidates[1].1 {
        return None;
    }
    let high = if candidates[0].1 > candidates[1].1 {
        candidates[0].0
    } else {
        candidates[1].0
    };
    if let Some(&(_, s)) = explicit.iter().find(|&&(n, _)| n == high) {
        Some(s)
    } else {
        // Other substituent on the same alkene carbon sits on the opposite side
        Some(-explicit[0].1)
    }
}

/// Detects a 6-membered aromatic benzene ring (`c1ccccc1`) and returns its cyclic vertex indices
/// with the substituted carbon (if unique) rotated to index `0`.
fn find_monosubstituted_benzene(g: &MolGraph) -> Option<(Vec<usize>, usize)> {
    let arom_c: Vec<usize> = (0..g.atoms.len())
        .filter(|&i| g.atoms[i].z == 6 && g.atoms[i].aromatic)
        .collect();
    if arom_c.len() != 6 {
        return None;
    }
    // Walk the 6-cycle
    let start = arom_c[0];
    let mut ring = vec![start];
    let mut prev = usize::MAX;
    while ring.len() < 6 {
        let cur = *ring.last()?;
        let next = g
            .neighbors(cur)
            .into_iter()
            .find(|&(n, ord, _)| ord == 4 && n != prev && g.atoms[n].z == 6 && g.atoms[n].aromatic)?
            .0;
        prev = cur;
        ring.push(next);
    }
    // Verify closure
    if !g.neighbors(ring[5]).iter().any(|&(n, ord, _)| n == ring[0] && ord == 4) {
        return None;
    }
    let mut sub_pos = Vec::new();
    for (pos, &ci) in ring.iter().enumerate() {
        let ext: Vec<usize> = g
            .neighbors(ci)
            .into_iter()
            .filter(|&(n, _, _)| !ring.contains(&n))
            .map(|(n, _, _)| n)
            .collect();
        if !ext.is_empty() {
            sub_pos.push((pos, ext[0]));
        }
    }
    if sub_pos.len() != 1 {
        return None;
    }
    let (rot, sub_atom) = sub_pos[0];
    ring.rotate_left(rot);
    Some((ring, sub_atom))
}

fn is_meta_director_on_graph(g: &MolGraph, ring_c: usize, sub_atom: usize) -> bool {
    let z = g.atoms[sub_atom].z;
    // -NO2: N(+1) bonded to O
    if z == 7 {
        let has_o = g
            .neighbors(sub_atom)
            .iter()
            .any(|&(n, _, _)| n != ring_c && g.atoms[n].z == 8);
        if has_o || g.atoms[sub_atom].charge > 0 {
            return true;
        }
        return false; // -NH2, -NHR -> ortho/para
    }
    // -OH, -OR, -Cl, -Br -> ortho/para
    if matches!(z, 8 | 9 | 17 | 35 | 53) {
        return false;
    }
    // Carbon substituents: -CN, -C(=O)R, -CF3 -> meta; -CH3/-alkyl -> ortho/para
    if z == 6 {
        let ext = g.neighbors(sub_atom);
        let has_multiple_to_no = ext.iter().any(|&(n, ord, _)| {
            n != ring_c && ((g.atoms[n].z == 8 && ord == 2) || (g.atoms[n].z == 7 && ord == 3))
        });
        let f_count = ext
            .iter()
            .filter(|&&(n, _, _)| n != ring_c && g.atoms[n].z == 9)
            .count();
        return has_multiple_to_no || f_count >= 2;
    }
    false
}

/// Applies a genuine graph-level organic reaction mutation to `smiles` and returns the
/// product canonical SMILES, Hill formula, and reaction classification.
pub fn apply_smiles_reaction(smiles: &str, reagent: &str) -> Result<SmilesReactionResult, ChemError> {
    let mut g = MolGraph::from_smiles(smiles)?;
    let r = reagent.trim().to_ascii_lowercase();
    let reaction_type: &'static str = match r.as_str() {
        "h2_pd" | "h2/pd" | "hydrogenation" => {
            if let Some((u, v)) = g
                .bonds
                .iter()
                .find(|b| (b.order == 2 || b.order == 3) && g.atoms[b.u].z == 6 && g.atoms[b.v].z == 6)
                .map(|b| (b.u, b.v))
            {
                g.set_bond_order(u, v, 1);
                "hydrogenation"
            } else {
                return Err(ChemError::InvalidStoichiometry(
                    "no alkene/alkyne C=C or C#C bond found for H2_Pd",
                ));
            }
        }
        "hbr" | "hbr_roor" | "h2o_h+" | "bh3_h2o2" => {
            let Some((u, v)) = g
                .bonds
                .iter()
                .find(|b| b.order == 2 && g.atoms[b.u].z == 6 && g.atoms[b.v].z == 6)
                .map(|b| (b.u, b.v))
            else {
                return Err(ChemError::InvalidStoichiometry(
                    "no C=C double bond found for alkene addition",
                ));
            };
            let hu = g.implicit_h(u);
            let hv = g.implicit_h(v);
            let markovnikov = r == "hbr" || r == "h2o_h+";
            let target = if markovnikov {
                if hu <= hv { u } else { v }
            } else if hu >= hv {
                u
            } else {
                v
            };
            g.set_bond_order(u, v, 1);
            let add_z = if r.starts_with("hbr") { 35 } else { 8 };
            let new_a = g.add_atom(add_z, 0);
            g.add_bond(target, new_a, 1);
            match r.as_str() {
                "hbr" => "markovnikov_hbr",
                "hbr_roor" => "anti_markovnikov_hbr",
                "h2o_h+" => "markovnikov_hydration",
                _ => "hydroboration_oxidation",
            }
        }
        "pcc" | "kmno4" => {
            let alcohol = g.bonds.iter().find_map(|b| {
                if b.order != 1 {
                    return None;
                }
                let (c_idx, o_idx) = if g.atoms[b.u].z == 6 && g.atoms[b.v].z == 8 {
                    (b.u, b.v)
                } else if g.atoms[b.v].z == 6 && g.atoms[b.u].z == 8 {
                    (b.v, b.u)
                } else {
                    return None;
                };
                if g.neighbors(o_idx).len() == 1 && !g.atoms[c_idx].aromatic {
                    Some((c_idx, o_idx))
                } else {
                    None
                }
            });
            if let Some((c_idx, o_idx)) = alcohol {
                let h_cnt = g.implicit_h(c_idx);
                if h_cnt == 0 {
                    return Err(ChemError::InvalidStoichiometry(
                        "tertiary alcohols resist PCC/KMnO4 oxidation",
                    ));
                }
                g.set_bond_order(c_idx, o_idx, 2);
                if r == "kmno4" && h_cnt >= 2 {
                    let o2 = g.add_atom(8, 0);
                    g.add_bond(c_idx, o2, 1);
                    "oxidation_carboxylic_acid"
                } else if h_cnt >= 2 {
                    "oxidation_aldehyde"
                } else {
                    "oxidation_ketone"
                }
            } else if r == "kmno4" {
                let aldehyde = g.bonds.iter().find_map(|b| {
                    if b.order != 2 {
                        return None;
                    }
                    let (c_idx, _) = if g.atoms[b.u].z == 6 && g.atoms[b.v].z == 8 {
                        (b.u, b.v)
                    } else if g.atoms[b.v].z == 6 && g.atoms[b.u].z == 8 {
                        (b.v, b.u)
                    } else {
                        return None;
                    };
                    if g.implicit_h(c_idx) >= 1 {
                        Some(c_idx)
                    } else {
                        None
                    }
                });
                if let Some(c_idx) = aldehyde {
                    let o2 = g.add_atom(8, 0);
                    g.add_bond(c_idx, o2, 1);
                    "oxidation_carboxylic_acid"
                } else {
                    return Err(ChemError::InvalidStoichiometry(
                        "no oxidizable alcohol or aldehyde found",
                    ));
                }
            } else {
                return Err(ChemError::InvalidStoichiometry(
                    "no oxidizable primary/secondary alcohol found",
                ));
            }
        }
        "nabh4" => {
            let carbonyl = g.bonds.iter().find_map(|b| {
                if b.order != 2 {
                    return None;
                }
                let (c_idx, o_idx) = if g.atoms[b.u].z == 6 && g.atoms[b.v].z == 8 {
                    (b.u, b.v)
                } else if g.atoms[b.v].z == 6 && g.atoms[b.u].z == 8 {
                    (b.v, b.u)
                } else {
                    return None;
                };
                // Avoid reducing carboxylic acids/esters directly with NaBH4
                let has_other_o = g
                    .neighbors(c_idx)
                    .iter()
                    .any(|&(n, _, _)| n != o_idx && g.atoms[n].z == 8);
                if has_other_o {
                    None
                } else {
                    Some((c_idx, o_idx))
                }
            });
            if let Some((c_idx, o_idx)) = carbonyl {
                g.set_bond_order(c_idx, o_idx, 1);
                "reduction_alcohol"
            } else {
                return Err(ChemError::InvalidStoichiometry(
                    "no aldehyde/ketone carbonyl found for NaBH4 reduction",
                ));
            }
        }
        "br2_febr3" | "hno3_h2so4" => {
            let (ring, sub_atom) = find_monosubstituted_benzene(&g).ok_or(
                ChemError::InvalidStoichiometry(
                    "EAS graph reaction requires a monosubstituted benzene ring",
                ),
            )?;
            let is_meta = is_meta_director_on_graph(&g, ring[0], sub_atom);
            let target = if is_meta { ring[2] } else { ring[3] };
            if r == "br2_febr3" {
                let br = g.add_atom(35, 0);
                g.add_bond(target, br, 1);
                if is_meta {
                    "eas_meta_bromination"
                } else {
                    "eas_para_bromination"
                }
            } else {
                let n = g.add_atom(7, 1);
                let o1 = g.add_atom(8, 0);
                let o2 = g.add_atom(8, -1);
                g.add_bond(target, n, 1);
                g.add_bond(n, o1, 2);
                g.add_bond(n, o2, 1);
                if is_meta {
                    "eas_meta_nitration"
                } else {
                    "eas_para_nitration"
                }
            }
        }
        _ => {
            return Err(ChemError::InvalidStoichiometry(
                "unsupported SMILES reaction reagent",
            ));
        }
    };
    let hill_formula = g.hill_formula();
    let product_smiles = g.to_smiles();
    Ok(SmilesReactionResult {
        product_smiles,
        hill_formula,
        reaction_type,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mol_graph_reactions_and_cip_stereo() {
        // Alkene Markovnikov vs anti-Markovnikov HBr
        let p_mark = apply_smiles_reaction("CC=C", "HBr").unwrap();
        assert_eq!(p_mark.hill_formula, "C3H7Br");
        assert_eq!(p_mark.reaction_type, "markovnikov_hbr");
        assert!(p_mark.product_smiles.contains("Br"));

        let p_anti = apply_smiles_reaction("CC=C", "HBr_ROOR").unwrap();
        assert_eq!(p_anti.hill_formula, "C3H7Br");
        assert_eq!(p_anti.reaction_type, "anti_markovnikov_hbr");
        // Verify Br is attached to a terminal CH2 (not middle CH)
        let gm = MolGraph::from_smiles(&p_mark.product_smiles).unwrap();
        let ga = MolGraph::from_smiles(&p_anti.product_smiles).unwrap();
        let br_m = gm.atoms.iter().position(|a| a.z == 35).unwrap();
        let br_a = ga.atoms.iter().position(|a| a.z == 35).unwrap();
        assert_eq!(gm.implicit_h(gm.neighbors(br_m)[0].0), 1); // CH-Br
        assert_eq!(ga.implicit_h(ga.neighbors(br_a)[0].0), 2); // CH2-Br

        // Primary alcohol oxidation: PCC -> aldehyde, KMnO4 -> carboxylic acid
        let ald = apply_smiles_reaction("CCO", "PCC").unwrap();
        assert_eq!(ald.hill_formula, "C2H4O");
        let acid = apply_smiles_reaction("CCO", "KMnO4").unwrap();
        assert_eq!(acid.hill_formula, "C2H4O2");
        // Ketone reduction
        let alc = apply_smiles_reaction("CC(=O)C", "NaBH4").unwrap();
        assert_eq!(alc.hill_formula, "C3H8O");

        // EAS benzene nitration & bromination (para vs meta) + matched ring closure digits
        let p_br_tol = apply_smiles_reaction("Cc1ccccc1", "Br2_FeBr3").unwrap();
        assert_eq!(p_br_tol.reaction_type, "eas_para_bromination");
        assert_eq!(p_br_tol.hill_formula, "C7H7Br");
        assert_eq!(p_br_tol.product_smiles.matches('1').count(), 2, "{}", p_br_tol.product_smiles);
        let m_br_nitro = apply_smiles_reaction("O=[N+]([O-])c1ccccc1", "Br2_FeBr3").unwrap();
        assert_eq!(m_br_nitro.reaction_type, "eas_meta_bromination");
        assert_eq!(m_br_nitro.hill_formula, "C6H4BrNO2");
        assert_eq!(m_br_nitro.product_smiles.matches('1').count(), 2, "{}", m_br_nitro.product_smiles);

        // CIP R/S tetrahedral centers (flipped @ vs @@ flips R <-> S)
        let g_r = MolGraph::from_smiles("N[C@H](C)C(=O)O").unwrap();
        let g_s = MolGraph::from_smiles("N[C@@H](C)C(=O)O").unwrap();
        assert_eq!(cip_rs_centers(&g_r)[0].1, "R");
        assert_eq!(cip_rs_centers(&g_s)[0].1, "S");
        let g_cfcl_1 = MolGraph::from_smiles("C[C@H](F)Cl").unwrap();
        let g_cfcl_2 = MolGraph::from_smiles("C[C@@H](F)Cl").unwrap();
        assert_ne!(cip_rs_centers(&g_cfcl_1)[0].1, cip_rs_centers(&g_cfcl_2)[0].1);

        // CIP E/Z alkenes
        let g_e = MolGraph::from_smiles("F/C=C/F").unwrap();
        let g_z = MolGraph::from_smiles("F/C=C\\F").unwrap();
        assert_eq!(cip_ez_alkenes(&g_e)[0].2, "E");
        assert_eq!(cip_ez_alkenes(&g_z)[0].2, "Z");
        let g_mixed = MolGraph::from_smiles("Cl/C(C)=C(\\F)Br").unwrap();
        assert_eq!(cip_ez_alkenes(&g_mixed)[0].2, "E");

        // Impossible hypervalence rejection
        assert!(MolGraph::from_smiles("C(C)(C)(C)(C)C").is_err());
        assert!(MolGraph::from_smiles("C=O=C").is_err());
        assert!(MolGraph::from_smiles("CFC").is_err());
    }
}
