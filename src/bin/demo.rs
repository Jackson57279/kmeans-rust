use kmeans::{load_iris, silhouette_score, KMeans};
use std::path::PathBuf;

/// Brute-force best label permutation accuracy (k <= 7).
/// Only valid when `k >= max(true_labels) + 1`.
fn accuracy_from_mapping(true_labels: &[usize], pred_labels: &[usize]) -> f64 {
    let n = true_labels.len();
    let k = pred_labels.iter().max().copied().unwrap_or(0) + 1;
    let max_true = true_labels.iter().max().copied().unwrap_or(0);
    if k <= max_true {
        return 0.0;
    }
    let mut best = 0usize;
    let mut perm: Vec<usize> = (0..k).collect();
    fn rec(perm: &mut Vec<usize>, k: usize, i: usize, true_labels: &[usize],
           pred_labels: &[usize], n: usize, best: &mut usize) {
        if i == k {
            let correct = (0..n).filter(|&j| {
                if true_labels[j] < perm.len() {
                    pred_labels[j] == perm[true_labels[j]]
                } else {
                    false
                }
            }).count();
            if correct > *best { *best = correct; }
            return;
        }
        for j in i..k {
            perm.swap(i, j);
            rec(perm, k, i + 1, true_labels, pred_labels, n, best);
            perm.swap(i, j);
        }
    }
    rec(&mut perm, k, 0, true_labels, pred_labels, n, &mut best);
    best as f64 / n as f64
}

fn main() -> Result<(), String> {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("data");
    p.push("iris.csv");
    let (x, y) = load_iris(&p)?;
    let classes: std::collections::BTreeSet<usize> = y.iter().copied().collect();
    println!("Loaded {} rows, {} features, classes = {:?}",
        x.len(), x[0].len(), classes);

    for &k in &[2usize, 3, 4] {
        let mut m = KMeans::new(k, 300, 20, 1e-6, 42);
        m.fit(&x);
        let sil = silhouette_score(&x, &m.labels);
        if k == 3 {
            let acc = accuracy_from_mapping(&y, &m.labels);
            println!("k={}: inertia = {:.3}, silhouette = {:.4}, accuracy = {:.4}, iters = {}",
                k, m.inertia, sil, acc, m.n_iter);
        } else {
            println!("k={}: inertia = {:.3}, silhouette = {:.4}, iters = {}",
                k, m.inertia, sil, m.n_iter);
        }
    }
    Ok(())
}
