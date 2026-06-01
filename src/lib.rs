//! From-scratch K-Means clustering with k-means++ initialisation.
//! No external crates. See README.md for the full derivation.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub fn sqdist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

pub fn dist(a: &[f64], b: &[f64]) -> f64 {
    sqdist(a, b).sqrt()
}

#[derive(Debug, Clone)]
pub struct KMeans {
    pub k: usize,
    pub max_iter: usize,
    pub n_init: usize,
    pub tol: f64,
    pub seed: u64,
    pub cluster_centers: Vec<Vec<f64>>,
    pub labels: Vec<usize>,
    pub inertia: f64,
    pub n_iter: usize,
}

impl KMeans {
    pub fn new(k: usize, max_iter: usize, n_init: usize, tol: f64, seed: u64) -> Self {
        Self { k, max_iter, n_init, tol, seed, cluster_centers: Vec::new(), labels: Vec::new(), inertia: f64::INFINITY, n_iter: 0 }
    }

    fn kmeans_pp(&self, x: &[Vec<f64>], state: &mut u64) -> Vec<Vec<f64>> {
        let n = x.len();
        // First centroid: pick uniformly
        let first = (self.next_u64(state) as usize) % n;
        let mut centers: Vec<Vec<f64>> = vec![x[first].clone()];
        let mut d2: Vec<f64> = vec![f64::INFINITY; n];
        for _ in 1..self.k {
            for i in 0..n {
                let d = sqdist(&x[i], centers.last().unwrap());
                if d < d2[i] { d2[i] = d; }
            }
            let total: f64 = d2.iter().sum();
            if total <= 0.0 {
                // All remaining points coincide with a centroid; pick uniformly.
                let pick = (self.next_u64(state) as usize) % n;
                centers.push(x[pick].clone());
                continue;
            }
            let r = self.rand_f64(state) * total;
            let mut cum = 0.0_f64;
            let mut pick = n - 1;
            for (i, v) in d2.iter().enumerate() {
                cum += *v;
                if cum >= r { pick = i; break; }
            }
            centers.push(x[pick].clone());
        }
        centers
    }

    fn lloyd(&self, x: &[Vec<f64>], mut centers: Vec<Vec<f64>>) -> (Vec<Vec<f64>>, Vec<usize>, f64, usize) {
        let n = x.len();
        let d = x[0].len();
        let k = self.k;
        let mut labels = vec![0usize; n];
        let mut iters = 0usize;
        for it in 1..=self.max_iter {
            // 1. Assignment.
            for i in 0..n {
                let mut best = 0usize;
                let mut best_d = sqdist(&x[i], &centers[0]);
                for j in 1..k {
                    let dj = sqdist(&x[i], &centers[j]);
                    if dj < best_d { best_d = dj; best = j; }
                }
                labels[i] = best;
            }
            // 2. Update.
            let mut new_centers = vec![vec![0.0_f64; d]; k];
            let mut counts = vec![0usize; k];
            for i in 0..n {
                let j = labels[i];
                counts[j] += 1;
                for t in 0..d { new_centers[j][t] += x[i][t]; }
            }
            for j in 0..k {
                if counts[j] == 0 {
                    // reseed with the point farthest from its current centroid
                    let mut far_i = 0usize;
                    let mut far_d = -1.0_f64;
                    for i in 0..n {
                        let di = sqdist(&x[i], &centers[labels[i]]);
                        if di > far_d { far_d = di; far_i = i; }
                    }
                    new_centers[j] = x[far_i].clone();
                } else {
                    for t in 0..d { new_centers[j][t] /= counts[j] as f64; }
                }
            }
            // 3. Convergence.
            let mut shift = 0.0_f64;
            for j in 0..k {
                let s = dist(&new_centers[j], &centers[j]);
                if s > shift { shift = s; }
            }
            centers = new_centers;
            if shift < self.tol {
                let inertia: f64 = (0..n).map(|i| sqdist(&x[i], &centers[labels[i]])).sum();
                return (centers, labels, inertia, it);
            }
            iters = it;
        }
        let inertia: f64 = (0..n).map(|i| sqdist(&x[i], &centers[labels[i]])).sum();
        (centers, labels, inertia, iters)
    }

    pub fn fit(&mut self, x: &[Vec<f64>]) -> &mut Self {
        let n = x.len();
        assert!(n > 0);
        assert!(self.k >= 1 && self.k <= n);
        let mut state = self.seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut best: Option<(Vec<Vec<f64>>, Vec<usize>, f64, usize)> = None;
        for _ in 0..self.n_init {
            let centers = self.kmeans_pp(x, &mut state);
            let res = self.lloyd(x, centers);
            if best.as_ref().map_or(true, |b| res.2 < b.2) {
                best = Some(res);
            }
        }
        let (centers, labels, inertia, n_iter) = best.unwrap();
        self.cluster_centers = centers;
        self.labels = labels;
        self.inertia = inertia;
        self.n_iter = n_iter;
        self
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Vec<usize> {
        assert!(!self.cluster_centers.is_empty(), "model has not been fitted yet");
        x.iter().map(|row| {
            let mut best = 0usize;
            let mut best_d = sqdist(row, &self.cluster_centers[0]);
            for j in 1..self.k {
                let dj = sqdist(row, &self.cluster_centers[j]);
                if dj < best_d { best_d = dj; best = j; }
            }
            best
        }).collect()
    }

    pub fn fit_predict(&mut self, x: &[Vec<f64>]) -> Vec<usize> {
        self.fit(x);
        self.labels.clone()
    }

    // PRNG helpers using xorshift64
    fn next_u64(&self, state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }
    fn rand_f64(&self, state: &mut u64) -> f64 {
        let v = self.next_u64(state) >> 11;
        (v as f64) / ((1u64 << 53) as f64)
    }
}

// ---- Metrics ------------------------------------------------------------

pub fn silhouette_score(x: &[Vec<f64>], labels: &[usize]) -> f64 {
    let n = x.len();
    assert_eq!(labels.len(), n);
    let mut d2 = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = sqdist(&x[i], &x[j]);
            d2[i][j] = d;
            d2[j][i] = d;
        }
    }
    let mut total = 0.0_f64;
    for i in 0..n {
        let own = labels[i];
        let same: Vec<usize> = (0..n).filter(|&j| j != i && labels[j] == own).collect();
        let a = if same.is_empty() { 0.0 } else {
            same.iter().map(|&j| d2[i][j]).sum::<f64>() / same.len() as f64
        };
        let other_clusters: std::collections::HashSet<usize> = (0..n)
            .filter(|&j| labels[j] != own)
            .map(|j| labels[j])
            .collect();
        let mut b = f64::INFINITY;
        for &c in &other_clusters {
            let members: Vec<usize> = (0..n).filter(|&j| j != i && labels[j] == c).collect();
            if members.is_empty() { continue; }
            let mean_c = members.iter().map(|&j| d2[i][j]).sum::<f64>() / members.len() as f64;
            if mean_c < b { b = mean_c; }
        }
        let s = if a == 0.0 && b.is_infinite() {
            0.0
        } else if a.max(b) == 0.0 {
            0.0
        } else {
            (b - a) / a.max(b)
        };
        total += s;
    }
    total / n as f64
}

// ---- Data loading --------------------------------------------------------

pub fn load_iris<P: AsRef<Path>>(path: P) -> Result<(Vec<Vec<f64>>, Vec<usize>), String> {
    let f = File::open(path.as_ref()).map_err(|e| format!("open: {}", e))?;
    let rdr = BufReader::new(f);
    let mut x: Vec<Vec<f64>> = Vec::new();
    let mut y: Vec<usize> = Vec::new();
    for (lineno, line) in rdr.lines().enumerate() {
        let line = line.map_err(|e| format!("read line {}: {}", lineno, e))?;
        if lineno == 0 { continue; }
        let cells: Vec<&str> = line.split(',').collect();
        if cells.len() < 5 { continue; }
        let mut feats = Vec::with_capacity(4);
        let mut bad = false;
        for c in &cells[..4] {
            match c.trim().parse::<f64>() { Ok(v) => feats.push(v), Err(_) => { bad = true; break; } }
        }
        if bad { continue; }
        let target: usize = match cells[4].trim().parse::<f64>() {
            Ok(v) => v as usize,
            Err(_) => continue,
        };
        x.push(feats);
        y.push(target);
    }
    Ok((x, y))
}
