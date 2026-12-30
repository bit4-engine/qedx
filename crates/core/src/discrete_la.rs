use alloc::vec;
use alloc::vec::Vec;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::ExactRat;

const MAX_GRAPH_NODES: usize = 4096;
const MAX_GRAPH_EDGES: usize = 65_536;

/// Shortest-path distance in an undirected graph with non-negative edge weights (`Dijkstra`).
/// Returns `None` if `src`/`dst` are out of bounds, graph exceeds safety bounds, or `dst` is unreachable.
pub fn dijkstra_shortest_path(
    n: usize,
    edges: &[(usize, usize, u64)],
    src: usize,
    dst: usize,
) -> Option<u64> {
    if n == 0 || n > MAX_GRAPH_NODES || edges.len() > MAX_GRAPH_EDGES || src >= n || dst >= n {
        return None;
    }
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    for &(u, v, w) in edges {
        if u >= n || v >= n {
            return None;
        }
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    let mut dist = vec![u64::MAX; n];
    let mut visited = vec![false; n];
    dist[src] = 0;

    for _ in 0..n {
        let mut best_u = None;
        let mut best_d = u64::MAX;
        for u in 0..n {
            if !visited[u] && dist[u] < best_d {
                best_d = dist[u];
                best_u = Some(u);
            }
        }
        let u = best_u?;
        if u == dst {
            return Some(dist[dst]);
        }
        visited[u] = true;
        for &(v, w) in &adj[u] {
            if !visited[v] {
                let cand = dist[u].saturating_add(w);
                if cand < dist[v] {
                    dist[v] = cand;
                }
            }
        }
    }
    (dist[dst] < u64::MAX).then_some(dist[dst])
}

fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Minimum spanning tree total weight for an undirected graph via Kruskal's algorithm.
/// Returns `None` if the graph is empty or disconnected.
pub fn kruskal_mst_weight(n: usize, edges: &[(usize, usize, u64)]) -> Option<u64> {
    if n == 0 || n > MAX_GRAPH_NODES || edges.len() > MAX_GRAPH_EDGES {
        return None;
    }
    if n == 1 {
        return Some(0);
    }
    let mut sorted: Vec<(usize, usize, u64)> = edges.to_vec();
    for &(u, v, _) in &sorted {
        if u >= n || v >= n {
            return None;
        }
    }
    sorted.sort_by_key(|e| e.2);

    let mut parent: Vec<usize> = (0..n).collect();
    let mut total: u64 = 0;
    let mut used: usize = 0;

    for (u, v, w) in sorted {
        let ru = dsu_find(&mut parent, u);
        let rv = dsu_find(&mut parent, v);
        if ru != rv {
            parent[ru] = rv;
            total = total.checked_add(w)?;
            used += 1;
            if used + 1 == n {
                return Some(total);
            }
        }
    }
    None
}

/// Exact `n`-th term of a 2nd-order linear recurrence:
/// `a_n = p * a_{n-1} + q * a_{n-2}`, with `0 <= n <= 30`.
pub fn linear_recurrence_nth(
    p: &ExactRat,
    q: &ExactRat,
    a0: &ExactRat,
    a1: &ExactRat,
    n: u32,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if n > 30 {
        return Err(QedxError::DomainError("recurrence index n must be <= 30"));
    }
    if n == 0 {
        return Ok(a0.clone());
    }
    if n == 1 {
        return Ok(a1.clone());
    }
    let mut prev2 = a0.clone();
    let mut prev1 = a1.clone();
    for _ in 2..=n {
        budget.consume(1)?;
        let term1 = p.mul(&prev1, budget)?;
        let term2 = q.mul(&prev2, budget)?;
        let cur = term1.add(&term2, budget)?;
        prev2 = prev1;
        prev1 = cur;
    }
    Ok(prev1)
}

/// 2D Gram-Schmidt orthogonal component:
/// `v_perp = v - ((v . u) / (u . u)) * u`.
pub fn gram_schmidt_2d_orth(
    u: &[ExactRat; 2],
    v: &[ExactRat; 2],
    budget: &mut Budget,
) -> QedxResult<[ExactRat; 2]> {
    let uu = u[0].mul(&u[0], budget)?.add(&u[1].mul(&u[1], budget)?, budget)?;
    if uu.is_zero() {
        return Err(QedxError::DomainError("reference vector u must be nonzero"));
    }
    let vu = v[0].mul(&u[0], budget)?.add(&v[1].mul(&u[1], budget)?, budget)?;
    let scale = vu.div(&uu, budget)?;
    let x = v[0].sub(&scale.mul(&u[0], budget)?, budget)?;
    let y = v[1].sub(&scale.mul(&u[1], budget)?, budget)?;
    Ok([x, y])
}

/// Exact 2-parameter ordinary least squares solution to `A^T A x = A^T b`
/// via exact 2x2 Cramer's rule.
pub fn least_squares_2param(
    a_rows: &[[ExactRat; 2]],
    b: &[ExactRat],
    budget: &mut Budget,
) -> QedxResult<[ExactRat; 2]> {
    if a_rows.len() < 2 || a_rows.len() != b.len() {
        return Err(QedxError::InvalidExpression(
            "least_squares_2param requires >= 2 rows matching b length",
        ));
    }
    let mut g00 = ExactRat::zero();
    let mut g01 = ExactRat::zero();
    let mut g11 = ExactRat::zero();
    let mut r0 = ExactRat::zero();
    let mut r1 = ExactRat::zero();
    for (row, rhs) in a_rows.iter().zip(b.iter()) {
        budget.consume(1)?;
        g00 = g00.add(&row[0].mul(&row[0], budget)?, budget)?;
        g01 = g01.add(&row[0].mul(&row[1], budget)?, budget)?;
        g11 = g11.add(&row[1].mul(&row[1], budget)?, budget)?;
        r0 = r0.add(&row[0].mul(rhs, budget)?, budget)?;
        r1 = r1.add(&row[1].mul(rhs, budget)?, budget)?;
    }
    let det = g00.mul(&g11, budget)?.sub(&g01.mul(&g01, budget)?, budget)?;
    if det.is_zero() {
        return Err(QedxError::DomainError("normal matrix A^T A is singular"));
    }
    let x0 = r0.mul(&g11, budget)?.sub(&g01.mul(&r1, budget)?, budget)?.div(&det, budget)?;
    let x1 = g00.mul(&r1, budget)?.sub(&r0.mul(&g01, budget)?, budget)?.div(&det, budget)?;
    Ok([x0, x1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn discrete_graph_and_exact_la_solvers() {
        let edges = [(0, 1, 2), (0, 2, 6), (1, 2, 3), (1, 3, 5), (2, 3, 1)];
        assert_eq!(dijkstra_shortest_path(4, &edges, 0, 3), Some(6));
        assert_eq!(dijkstra_shortest_path(4, &[(0, 1, 2)], 0, 3), None);
        assert_eq!(kruskal_mst_weight(4, &edges), Some(6));
        assert_eq!(kruskal_mst_weight(4, &[(0, 1, 2), (2, 3, 4)]), None);

        let mut b = Budget::default_native();
        let fib7 = linear_recurrence_nth(
            &ExactRat::one(),
            &ExactRat::one(),
            &ExactRat::zero(),
            &ExactRat::one(),
            7,
            &mut b,
        )
        .unwrap();
        assert_eq!(fib7, ExactRat::from_i64(13));
        assert!(
            linear_recurrence_nth(
                &ExactRat::one(),
                &ExactRat::one(),
                &ExactRat::zero(),
                &ExactRat::one(),
                31,
                &mut b,
            )
            .is_err()
        );

        let u = [ExactRat::from_i64(1), ExactRat::from_i64(1)];
        let v = [ExactRat::from_i64(2), ExactRat::from_i64(0)];
        let orth = gram_schmidt_2d_orth(&u, &v, &mut b).unwrap();
        assert_eq!(orth[0], ExactRat::from_i64(1));
        assert_eq!(orth[1], ExactRat::from_i64(-1));
        // Orthogonality check: u . v_perp == 0
        let dot = u[0].mul(&orth[0], &mut b).unwrap().add(&u[1].mul(&orth[1], &mut b).unwrap(), &mut b).unwrap();
        assert!(dot.is_zero());

        // Fit y = 2*x + 1 exactly on (0,1), (1,3), (2,5)
        let a_rows = [
            [ExactRat::from_i64(0), ExactRat::one()],
            [ExactRat::from_i64(1), ExactRat::one()],
            [ExactRat::from_i64(2), ExactRat::one()],
        ];
        let y = [
            ExactRat::from_i64(1),
            ExactRat::from_i64(3),
            ExactRat::from_i64(5),
        ];
        let coef = least_squares_2param(&a_rows, &y, &mut b).unwrap();
        assert_eq!(coef[0].to_string(), "2");
        assert_eq!(coef[1].to_string(), "1");
    }
}
