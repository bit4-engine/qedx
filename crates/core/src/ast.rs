use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};

use crate::budget::Budget;
use crate::error::QedxResult;
use crate::num::{ExactInt, ExactRat};

/// Handle to a hash-consed expression node inside an [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExprId(pub u32);

/// Handle to an interned symbolic variable name inside an [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConstKind {
    Pi,
    E,
    ImagI,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Factorial,
    Sin,
    Cos,
    Tan,
    Sec,
    Csc,
    Cot,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Ln,
    Log10,
    Log2,
    Exp,
    Floor,
    Ceil,
    Round,
    Sign,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RelOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExprNode {
    Rat(ExactRat),
    Const(ConstKind),
    Var(SymId),
    Add(Vec<ExprId>),
    Mul(Vec<ExprId>),
    Pow(ExprId, ExprId),
    Unary(UnaryOp, ExprId),
    Rel(RelOp, ExprId, ExprId),
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Deterministic FNV-1a 64-bit hasher for `no_std` hash-consing.
struct Fnv1aHasher(u64);

impl Fnv1aHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    #[inline]
    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }
}

impl Hasher for Fnv1aHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }
}

#[inline]
fn hash_node(node: &ExprNode) -> u64 {
    let mut h = Fnv1aHasher::new();
    node.hash(&mut h);
    h.finish()
}

/// Hash-consed expression arena (DAG) with `O(1)` structural equality and cloning.
#[derive(Debug, Clone)]
pub struct ExprArena {
    nodes: Vec<ExprNode>,
    table: Vec<u32>,
    syms: Vec<String>,
}

impl Default for ExprArena {
    fn default() -> Self {
        Self::new()
    }
}

impl ExprArena {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            table: vec![EMPTY_SLOT; 64],
            syms: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn node(&self, id: ExprId) -> &ExprNode {
        &self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn sym_name(&self, sym: SymId) -> &str {
        &self.syms[sym.0 as usize]
    }

    pub fn intern_sym(&mut self, name: &str) -> SymId {
        if let Some(pos) = self.syms.iter().position(|s| s == name) {
            return SymId(pos as u32);
        }
        let id = SymId(self.syms.len() as u32);
        self.syms.push(name.to_string());
        id
    }

    /// Intern a node into the arena. Existing identical nodes return their existing `ExprId`
    /// without consuming node budget.
    pub fn intern(&mut self, node: ExprNode, budget: &mut Budget) -> QedxResult<ExprId> {
        let h = hash_node(&node);
        let mask = self.table.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = self.table[idx];
            if slot == EMPTY_SLOT {
                break;
            }
            if self.nodes[slot as usize] == node {
                return Ok(ExprId(slot));
            }
            idx = (idx + 1) & mask;
        }

        budget.check_nodes(self.nodes.len() + 1)?;
        budget.consume(1)?;

        let new_id = self.nodes.len() as u32;
        self.nodes.push(node);

        if (self.nodes.len() * 10) >= (self.table.len() * 7) {
            self.rehash();
        } else {
            self.table[idx] = new_id;
        }
        Ok(ExprId(new_id))
    }

    fn rehash(&mut self) {
        let new_cap = self.table.len() * 2;
        let mut new_table = vec![EMPTY_SLOT; new_cap];
        let mask = new_cap - 1;
        for (id, node) in self.nodes.iter().enumerate() {
            let h = hash_node(node);
            let mut idx = (h as usize) & mask;
            while new_table[idx] != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            new_table[idx] = id as u32;
        }
        self.table = new_table;
    }

    pub fn rat(&mut self, r: ExactRat, budget: &mut Budget) -> QedxResult<ExprId> {
        self.intern(ExprNode::Rat(r), budget)
    }

    pub fn int(&mut self, v: i64, budget: &mut Budget) -> QedxResult<ExprId> {
        self.intern(ExprNode::Rat(ExactRat::from_i64(v)), budget)
    }

    pub fn exact_int(&mut self, v: ExactInt, budget: &mut Budget) -> QedxResult<ExprId> {
        self.intern(ExprNode::Rat(ExactRat::from_int(v)), budget)
    }

    pub fn var(&mut self, name: &str, budget: &mut Budget) -> QedxResult<ExprId> {
        let sym = self.intern_sym(name);
        self.intern(ExprNode::Var(sym), budget)
    }

    pub fn sym_var(&mut self, sym: SymId, budget: &mut Budget) -> QedxResult<ExprId> {
        self.intern(ExprNode::Var(sym), budget)
    }

    pub fn sym_const(&mut self, kind: ConstKind, budget: &mut Budget) -> QedxResult<ExprId> {
        self.intern(ExprNode::Const(kind), budget)
    }

    pub fn add(&mut self, terms: Vec<ExprId>, budget: &mut Budget) -> QedxResult<ExprId> {
        if terms.is_empty() {
            return self.int(0, budget);
        }
        if terms.len() == 1 {
            return Ok(terms[0]);
        }
        self.intern(ExprNode::Add(terms), budget)
    }

    pub fn mul(&mut self, factors: Vec<ExprId>, budget: &mut Budget) -> QedxResult<ExprId> {
        if factors.is_empty() {
            return self.int(1, budget);
        }
        if factors.len() == 1 {
            return Ok(factors[0]);
        }
        self.intern(ExprNode::Mul(factors), budget)
    }

    pub fn pow(&mut self, base: ExprId, exp: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
        self.intern(ExprNode::Pow(base, exp), budget)
    }

    pub fn unary(&mut self, op: UnaryOp, arg: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
        self.intern(ExprNode::Unary(op, arg), budget)
    }

    pub fn neg(&mut self, arg: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
        self.unary(UnaryOp::Neg, arg, budget)
    }

    pub fn sub(&mut self, a: ExprId, b: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
        let neg_b = self.neg(b, budget)?;
        self.add(vec![a, neg_b], budget)
    }

    pub fn div(&mut self, a: ExprId, b: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
        let minus_one = self.int(-1, budget)?;
        let inv_b = self.pow(b, minus_one, budget)?;
        self.mul(vec![a, inv_b], budget)
    }

    pub fn rel(
        &mut self,
        op: RelOp,
        lhs: ExprId,
        rhs: ExprId,
        budget: &mut Budget,
    ) -> QedxResult<ExprId> {
        self.intern(ExprNode::Rel(op, lhs, rhs), budget)
    }

    /// Deterministic canonical ordering used when normalizing `Add` and `Mul` nodes.
    ///
    /// Note: `Var < Const < Unary < Pow < Mul < Add < Rat < Rel` in general ordering,
    /// placing symbolic terms before trailing constant terms in sums (e.g. `x + 1`),
    /// while `simplify` places numeric coefficients first inside `Mul` (`2 * x`).
    pub fn cmp_expr(&self, a: ExprId, b: ExprId) -> Ordering {
        if a == b {
            return Ordering::Equal;
        }
        let na = self.node(a);
        let nb = self.node(b);
        let ra = node_rank(na);
        let rb = node_rank(nb);
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (na, nb) {
            (ExprNode::Var(sa), ExprNode::Var(sb)) => self.sym_name(*sa).cmp(self.sym_name(*sb)),
            (ExprNode::Const(ca), ExprNode::Const(cb)) => ca.cmp(cb),
            (ExprNode::Unary(oa, xa), ExprNode::Unary(ob, xb)) => {
                oa.cmp(ob).then_with(|| self.cmp_expr(*xa, *xb))
            }
            (ExprNode::Pow(ba, ea), ExprNode::Pow(bb, eb)) => {
                self.cmp_expr(*ba, *bb).then_with(|| self.cmp_expr(*ea, *eb))
            }
            (ExprNode::Mul(fa), ExprNode::Mul(fb)) => self.cmp_slice(fa, fb),
            (ExprNode::Add(ta), ExprNode::Add(tb)) => self.cmp_slice(ta, tb),
            (ExprNode::Rat(ra), ExprNode::Rat(rb)) => ra.cmp(rb),
            (ExprNode::Rel(oa, la, ra), ExprNode::Rel(ob, lb, rb)) => oa
                .cmp(ob)
                .then_with(|| self.cmp_expr(*la, *lb))
                .then_with(|| self.cmp_expr(*ra, *rb)),
            _ => Ordering::Equal,
        }
    }

    fn cmp_slice(&self, a: &[ExprId], b: &[ExprId]) -> Ordering {
        let len = a.len().min(b.len());
        for i in 0..len {
            let ord = self.cmp_expr(a[i], b[i]);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }

    /// Collect all deduplicated free variables occurring in `root`, sorted by symbol name.
    pub fn free_vars(&self, root: ExprId) -> Vec<SymId> {
        let mut vars = Vec::new();
        self.collect_vars(root, &mut vars);
        vars.sort_by(|&a, &b| self.sym_name(a).cmp(self.sym_name(b)));
        vars.dedup();
        vars
    }

    fn collect_vars(&self, id: ExprId, out: &mut Vec<SymId>) {
        match self.node(id) {
            ExprNode::Rat(_) | ExprNode::Const(_) => {}
            ExprNode::Var(s) => out.push(*s),
            ExprNode::Add(items) | ExprNode::Mul(items) => {
                for &child in items {
                    self.collect_vars(child, out);
                }
            }
            ExprNode::Pow(b, e) => {
                self.collect_vars(*b, out);
                self.collect_vars(*e, out);
            }
            ExprNode::Unary(_, x) => self.collect_vars(*x, out),
            ExprNode::Rel(_, l, r) => {
                self.collect_vars(*l, out);
                self.collect_vars(*r, out);
            }
        }
    }
}

#[inline]
const fn node_rank(n: &ExprNode) -> u8 {
    match n {
        ExprNode::Var(_) => 0,
        ExprNode::Const(_) => 1,
        ExprNode::Unary(_, _) => 2,
        ExprNode::Pow(_, _) => 3,
        ExprNode::Mul(_) => 4,
        ExprNode::Add(_) => 5,
        ExprNode::Rat(_) => 6,
        ExprNode::Rel(_, _, _) => 7,
    }
}
