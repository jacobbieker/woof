//! TRiSK identity residuals of a derived mesh (G2 of hex in-run AMR).
//!
//! Needs: Thuburn et al. 2009 (JCP 228, 8321), Ringler et al. 2010 (JCP 229, 3065).
//! Unit sphere. `weightsOnEdge` is stored with `dvEdge[e'] / dcEdge[e]` folded in,
//! so the tangential reconstruction is `v_e = sum_e' w[e][e'] u[e']`.

use super::derive::MpasMesh;

/// Measured residuals; `unpaired` and the Euler flags are exact, the rest relative.
#[derive(Debug, Clone, Copy)]
pub struct TriskResiduals {
    /// max |w_ee' dc_e dv_e + w_e'e dc_e' dv_e'| / max |w_ee' dc_e dv_e|.
    pub antisymmetry: f64,
    /// Pairs (e, e') whose reverse pair (e', e) is absent.
    pub unpaired: usize,
    /// max_e |sum_e' w_ee' u_e' - (psi_c1 - psi_c0)/dc_e| / max |u|, for u = -dpsi/dv.
    pub geostrophic: f64,
    /// n_e == 3 n_c - 6 and n_v == 2 n_c - 4.
    pub euler: bool,
}

/// A smooth, non-symmetric vertex streamfunction, so no row cancels by accident.
fn psi_of(p: [f64; 3]) -> f64 {
    p[2] * (1.0 + 0.4 * p[0]) + 0.3 * p[0] * p[1] * p[2] + 0.2 * p[1] * p[1] * p[0] - 0.1 * p[0]
}

/// TRiSK identities of `m`: weight antisymmetry, geostrophic-mode residual, Euler counts.
///
/// Args: a derived mesh. Returns: [`TriskResiduals`].
pub fn trisk_residuals(m: &MpasMesh) -> TriskResiduals {
    let me2 = m.max_edges2;
    let lookup = |e: usize, f: usize| -> Option<f64> {
        let n = m.n_edges_on_edge[e] as usize;
        (0..n).find(|&s| m.edges_on_edge[e * me2 + s] == f as i32).map(|s| m.weights_on_edge[e * me2 + s])
    };
    let (mut worst, mut scale, mut unpaired) = (0.0f64, 0.0f64, 0usize);
    for e in 0..m.n_edges {
        for s in 0..m.n_edges_on_edge[e] as usize {
            let f = m.edges_on_edge[e * me2 + s] as usize;
            let a = m.weights_on_edge[e * me2 + s] * m.dc_edge[e] * m.dv_edge[e];
            scale = scale.max(a.abs());
            match lookup(f, e) {
                Some(w) => worst = worst.max((a + w * m.dc_edge[f] * m.dv_edge[f]).abs()),
                None => unpaired += 1,
            }
        }
    }
    let psi_v: Vec<f64> = m.vertex_xyz.iter().map(|&p| psi_of(p)).collect();
    let u: Vec<f64> = (0..m.n_edges)
        .map(|e| {
            let (v1, v2) = (m.vertices_on_edge[2 * e] as usize, m.vertices_on_edge[2 * e + 1] as usize);
            -(psi_v[v2] - psi_v[v1]) / m.dv_edge[e]
        })
        .collect();
    let mut psi_c = vec![0.0f64; m.n_cells];
    for v in 0..m.n_vertices {
        for s in 0..m.vertex_degree {
            psi_c[m.cells_on_vertex[v * m.vertex_degree + s] as usize] +=
                m.kite_areas_on_vertex[v * m.vertex_degree + s] * psi_v[v];
        }
    }
    for c in 0..m.n_cells {
        psi_c[c] /= m.area_cell[c];
    }
    let umax = u.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
    let mut geo = 0.0f64;
    for e in 0..m.n_edges {
        let perp: f64 = (0..m.n_edges_on_edge[e] as usize)
            .map(|s| m.weights_on_edge[e * me2 + s] * u[m.edges_on_edge[e * me2 + s] as usize])
            .sum();
        let grad = (psi_c[m.cells_on_edge[2 * e + 1] as usize] - psi_c[m.cells_on_edge[2 * e] as usize]) / m.dc_edge[e];
        geo = geo.max((perp - grad).abs());
    }
    TriskResiduals {
        antisymmetry: if scale > 0.0 { worst / scale } else { 0.0 },
        unpaired,
        geostrophic: geo / umax,
        euler: m.n_edges == 3 * m.n_cells - 6 && m.n_vertices == 2 * m.n_cells - 4,
    }
}
