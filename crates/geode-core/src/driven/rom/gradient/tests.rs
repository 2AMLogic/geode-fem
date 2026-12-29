//! Compare against the full-order direct adjoint, never finite differences.
use super::*;
use crate::assembly::hcurl_space::HcurlSpace;
use crate::assembly::nedelec::tet_centroid;
use crate::driven::s_sensitivity::{SDesign, SNetwork, s_matrix_sensitivity_sweep};
use crate::mesh::{cube_tet_mesh, pec_interior_mask_from_triangles};
use crate::testing::{TestBackend as B, test_device};

// Two controls on the SAME plain basis. The true ROM derivative uses
// conj(V) A_r^{-T} V^T b_q on the left. Reciprocity reuse uses V y_q.
fn controls(rom: &DrivenRom<'_>, mass: &DrivenOperator, omega: f64) -> (Vec<c64>, Vec<c64>) {
    let k = rom.reduced_order();
    let mut at = rom.reduced_matrix(omega, &[], &[]);
    for i in 0..k {
        for j in 0..i {
            at.swap(i * k + j, j * k + i);
        }
    }
    let ys = rom.try_reduced_solve(omega, &[], &[]).unwrap();
    let xs: Vec<_> = ys.iter().map(|y| rom.reconstruct_interior(y)).collect();
    let mx: Vec<_> = xs
        .iter()
        .map(|x| triplet_matvec_c(mass.rows(), mass.cols(), mass.m_vals(), x, rom.n))
        .collect();
    let mut derivative = Vec::new();
    let mut reuse = Vec::new();
    for (q, b) in rom.b_hat.iter().enumerate() {
        let rhs: Vec<_> = rom.basis.iter().map(|v| dot_t(v, b) * omega).collect();
        let z = dense_solve(&at, &rhs, k).unwrap();
        let mut dual = vec![c64::default(); rom.n];
        for (v, zj) in rom.basis.iter().zip(z) {
            for (d, vi) in dual.iter_mut().zip(v) {
                *d += vi.conj() * zj;
            }
        }
        for (p, m) in mx.iter().enumerate() {
            let scale = rom.gradient_scale(omega, q, p) * (-omega * omega);
            derivative.push(scale * dot_t(&dual, m));
            reuse.push(scale * dot_t(&xs[q], m));
        }
    }
    (derivative, reuse)
}

fn relative(ds: &[c64], reference: &[c64]) -> f64 {
    assert_eq!(ds.len(), reference.len());
    let diff: Vec<_> = ds.iter().zip(reference).map(|(a, b)| *a - *b).collect();
    let err = vec_norm(&diff) / vec_norm(reference);
    assert!(err.is_finite());
    err
}

#[test]
fn resonant_line() {
    compare(false);
}

#[test]
fn two_port_line() {
    compare(true);
}

fn compare(two: bool) {
    // PEC plates at y=0,1. The one-port line is shorted at z=1,
    // crossing the input impedance pole near π/2.
    let mesh = cube_tet_mesh(3, 1.0);
    let plane = |axis: usize, end: f64| {
        mesh.boundary_faces()
            .into_iter()
            .filter(|f| f.iter().all(|&i| mesh.nodes[i as usize][axis] == end))
            .collect::<Vec<_>>()
    };
    let front = plane(2, 0.0);
    let back = plane(2, 1.0);
    let mut pec = plane(1, 0.0);
    pec.extend(plane(1, 1.0));
    if !two {
        pec.extend_from_slice(&back);
    }
    let mask = pec_interior_mask_from_triangles(&mesh.edges(), &[&pec]);
    let bcs = DrivenBcs {
        pec_interior_mask: &mask,
    };
    let mut ports = vec![LumpedPort {
        faces: &front,
        e_hat: [0., 1., 0.],
        resistance: 1.,
        width: 1.,
        length: 1.,
        v_inc: c64::new(1., 0.3),
    }];
    if two {
        ports.push(LumpedPort {
            faces: &back,
            resistance: 1.7,
            v_inc: c64::new(0.4, -0.8),
            ..ports[0]
        });
    }
    let n = ports.len();
    let space = HcurlSpace::build(&mesh, ElementOrder::P1);
    let eps = vec![c64::new(1., 0.); mesh.n_tets()];
    let region: Vec<_> = (0..mesh.n_tets())
        .map(|t| (tet_centroid(&mesh, t)[2] < 0.55).then_some(0))
        .collect();
    let ind: Vec<_> = region
        .iter()
        .map(|r| if r.is_some() { eps[0] } else { c64::default() })
        .collect();
    let design = MaterialDesign::from_regions(region, vec!["slab".into()])
        .unwrap()
        .with_components(true, false)
        .with_sigma(true);
    let net = SNetwork {
        space: &space,
        mesh: &mesh,
        materials: DrivenMaterials::Scalar(&eps),
        sigma_tet: None,
        bcs: &bcs,
        lumped: &ports,
        wave: &[],
        surfaces: &[],
    };
    let grid: Vec<_> = (0..=20).map(|i| 0.3 + 1.7 * i as f64 / 20.).collect();
    let device = test_device();
    let dense = s_matrix_sensitivity_sweep::<B>(
        &net,
        &grid,
        &SDesign {
            material: Some(design.clone()),
            ..Default::default()
        },
        &Default::default(),
        &device,
    )
    .unwrap();
    let zero = CurrentSource {
        j_tet: vec![[c64::default(); 3]; mesh.n_tets()],
    };
    let op = DrivenOperator::assemble::<B>(
        &mesh,
        DrivenMaterials::Scalar(&eps),
        None,
        &bcs,
        &ports,
        &[],
        &zero,
        &device,
    )
    .unwrap();
    let mass = DrivenOperator::assemble::<B>(
        &mesh,
        DrivenMaterials::Scalar(&ind),
        None,
        &bcs,
        &[],
        &[],
        &zero,
        &device,
    )
    .unwrap();
    let ep = SParam::EpsPrime { region: 0 };
    let sig = SParam::Sigma { region: 0 };
    assert_eq!(dense.params, [ep, sig]);
    assert!(
        dense
            .points
            .iter()
            .all(|p| p.n_factorizations == 1 && p.n_adjoint_solves == 0)
    );
    for count in [1, 2, 3, 4] {
        let settings = RomSettings {
            tolerance: 0.,
            max_snapshots: count,
        };
        let rom = DrivenRom::build_with_adjoints(&op, &grid, &settings, &mut |_| {}).unwrap();
        let plain = DrivenRom::build_with(
            &op,
            &grid,
            &RomSettings {
                max_snapshots: 2 * count,
                ..settings
            },
            RomDrive::PerPort,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(rom.reduced_order(), plain.reduced_order());
        assert_eq!(rom.snapshot_omegas().len(), count);
        assert_eq!(plain.snapshot_omegas().len(), 2 * count);
        let grad = rom
            .prepare_gradient::<B>(&mesh, &bcs, &design, ep, &device)
            .unwrap();
        let sigma = rom
            .prepare_gradient::<B>(&mesh, &bcs, &design, sig, &device)
            .unwrap();
        assert!(matches!(
            rom.prepare_gradient::<B>(
                &mesh,
                &bcs,
                &design,
                SParam::EpsDoublePrime { region: 0 },
                &device
            ),
            Err(RomError::InvalidParameter(_))
        ));
        assert!(matches!(
            plain.prepare_gradient::<B>(&mesh, &bcs, &design, ep, &device),
            Err(RomError::InvalidParameter(_))
        ));
        let mut worst_snapshot = 0.0_f64;
        let mut worst = [0.0_f64; 4];
        for point in &dense.points {
            let w = point.omega;
            let (base, reuse) = controls(&plain, &mass, w);
            let g = grad.evaluate(w).unwrap();
            let err = relative(&g.ds, &point.ds[0])
                .max(relative(&sigma.evaluate(w).unwrap().ds, &point.ds[1]));
            let baseline = relative(&base, &point.ds[0]);
            let reused = relative(&reuse, &point.ds[0]);
            assert!(g.indicator.is_finite() && g.indicator >= 0.);
            if rom.snapshot_omegas().contains(&w) {
                worst_snapshot = worst_snapshot.max(err);
                assert!(err < 1e-10, "snapshot {w}: {err:e}");
            }
            if count == 1 && w == grid[0] {
                // Negative control at an interpolated frequency. Replacing
                // the transpose by a Hermitian product corrupts even S11.
                let y = rom.try_reduced_solve(w, &[], &[]).unwrap();
                let x = rom.reconstruct_interior(&y[0]);
                let mx = triplet_matvec_c(mass.rows(), mass.cols(), mass.m_vals(), &x, rom.n);
                let wrong = rom.gradient_scale(w, 0, 0) * (-w * w) * dot_h(&x, &mx);
                assert!(relative(&[wrong], &point.ds[0][..1]) > 1e-3);
            }
            if plain.snapshot_omegas().contains(&w) {
                assert!(reused < 1e-10);
            }
            for (max, x) in worst.iter_mut().zip([
                baseline,
                reused,
                err,
                err / g.indicator.max(f64::MIN_POSITIVE),
            ]) {
                *max = max.max(x);
            }
        }
        // At three snapshots the enriched derivative beats the actual
        // plain ROM derivative at equal k. Reuse is a different estimator
        // and uses twice as many full-order solves on this plain basis.
        if count == 3 {
            assert!(worst[2] < worst[0], "equal-order comparison {worst:?}");
        }
        eprintln!(
            "ports={n} k={} snapshot={worst_snapshot:e} LU/backsolves={}/{} plain/reuse/enriched/error:indicator={worst:?}",
            rom.reduced_order(),
            count,
            n * count
        );
    }
}
