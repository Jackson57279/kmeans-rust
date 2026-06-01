use kmeans::{dist, silhouette_score, sqdist, KMeans};

fn approx(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() < eps, "{} !~= {} (eps={})", a, b, eps);
}

#[test]
fn sqdist_dist_basic() {
    approx(sqdist(&[1.0, 2.0], &[4.0, 6.0]), 25.0, 1e-12);
    approx(dist(&[1.0, 2.0], &[4.0, 6.0]), 5.0, 1e-12);
}

#[test]
fn three_blobs_recovered() {
    // 1D blobs at -5, +5, +100. The mapping test isn't done here, but
    // we expect labels to split into 3 contiguous groups of 3.
    let x: Vec<Vec<f64>> = (0..9).map(|i| vec![[-5.0, -4.0, -6.0, 5.0, 6.0, 4.0, 100.0, 101.0, 99.0][i] as f64]).collect();
    let mut m = KMeans::new(3, 100, 10, 1e-6, 0);
    m.fit(&x);
    assert_eq!(m.labels.len(), 9);
    let mut counts = [0usize; 3];
    for &l in &m.labels { counts[l] += 1; }
    let mut v: Vec<usize> = counts.to_vec();
    v.sort();
    assert_eq!(v, vec![3, 3, 3]);
}

#[test]
fn k_equals_one() {
    let x: Vec<Vec<f64>> = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
    let mut m = KMeans::new(1, 100, 1, 1e-6, 0);
    m.fit(&x);
    assert_eq!(m.labels, vec![0, 0, 0]);
    approx(m.cluster_centers[0][0], 3.0, 1e-9);
    approx(m.cluster_centers[0][1], 4.0, 1e-9);
}

#[test]
fn k_equals_n_centers_are_points() {
    let x: Vec<Vec<f64>> = vec![vec![1.0], vec![2.0], vec![3.0]];
    let mut m = KMeans::new(3, 1, 1, 1e-6, 0);
    m.fit(&x);
    let mut cs: Vec<f64> = m.cluster_centers.iter().map(|c| c[0]).collect();
    cs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(cs, vec![1.0, 2.0, 3.0]);
}

#[test]
fn inertia_decreases_with_k() {
    let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64, 0.0]).collect();
    let mut m2 = KMeans::new(2, 100, 20, 1e-6, 42);
    m2.fit(&x);
    let mut m4 = KMeans::new(4, 100, 20, 1e-6, 42);
    m4.fit(&x);
    assert!(m4.inertia <= m2.inertia + 1e-6);
}

#[test]
fn deterministic_with_seed() {
    let x: Vec<Vec<f64>> = (0..30).map(|i| vec![(i % 7) as f64, (i % 5) as f64]).collect();
    let mut a = KMeans::new(3, 100, 5, 1e-6, 123);
    a.fit(&x);
    let mut b = KMeans::new(3, 100, 5, 1e-6, 123);
    b.fit(&x);
    assert_eq!(a.labels, b.labels);
}

#[test]
fn predict_after_fit() {
    let x: Vec<Vec<f64>> = vec![
        vec![0.0, 0.0], vec![0.1, 0.0], vec![10.0, 10.0], vec![10.1, 10.0],
    ];
    let mut m = KMeans::new(2, 100, 5, 1e-6, 0);
    m.fit(&x);
    let out = m.predict(&[vec![0.05, 0.0], vec![10.05, 10.0]]);
    let p0 = m.predict(&[vec![0.0, 0.0]])[0];
    let p1 = m.predict(&[vec![10.0, 10.0]])[0];
    assert_eq!(out[0], p0);
    assert_eq!(out[1], p1);
    assert_ne!(p0, p1);
}

#[test]
#[should_panic]
fn predict_before_fit_panics() {
    let m = KMeans::new(2, 100, 1, 1e-6, 0);
    let _ = m.predict(&[vec![0.0, 0.0]]);
}

#[test]
fn silhouette_well_separated() {
    let x: Vec<Vec<f64>> = vec![
        vec![0.0, 0.0], vec![0.1, 0.0], vec![0.0, 0.1], vec![0.1, 0.1],
        vec![10.0, 10.0], vec![10.1, 10.0], vec![10.0, 10.1], vec![10.1, 10.1],
    ];
    let labels = vec![0, 0, 0, 0, 1, 1, 1, 1];
    let s = silhouette_score(&x, &labels);
    assert!(s > 0.95, "s = {}", s);
}

#[test]
fn silhouette_interleaved() {
    let x: Vec<Vec<f64>> = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let labels = vec![0, 1, 0, 1];
    let s = silhouette_score(&x, &labels);
    assert!(s < 0.5);
}
