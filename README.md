# K-Means (Rust)

A from-scratch **K-Means** clustering algorithm with **k-means++**
initialisation, multiple restarts, and a numerically stable
**silhouette score** evaluator. Pure Rust — **no external crates**.

## The math

K-Means partitions `n` points into `k` clusters by minimising the
**within-cluster sum of squared distances** to the cluster centroid:

```
J = sum_i  || x_i - c_{z_i} ||^2
```

where `z_i in {0, ..., k-1}` is the assignment of point `i` and
`c_j` is the centroid of cluster `j`. The algorithm alternates:

1. **Assignment**:  `z_i = argmin_j  || x_i - c_j ||^2`
2. **Update**:      `c_j = (1 / |S_j|) * sum_{i in S_j} x_i`

**k-means++ initialisation** (Arthur & Vassilvitskii 2007):
- Pick the first centroid uniformly at random.
- For each subsequent centroid, pick a point with probability
  proportional to its squared distance to the nearest already-chosen
  centroid. This spreads the seeds out and dramatically reduces
  empty-cluster / poor-local-optimum issues.

We run `n_init` random restarts and keep the result with the lowest
final inertia. Empty clusters are reseeded with the point farthest
from its current centroid.

## Project layout

| File | Purpose |
|---|---|
| `Cargo.toml` | Crate manifest |
| `src/lib.rs` | `KMeans`, `silhouette_score`, `load_iris` |
| `src/bin/demo.rs` | Clusters Iris, reports inertia / silhouette / accuracy |
| `tests/lib.rs` | 10 unit tests |
| `data/iris.csv` | 150 x 4 dataset (3 classes) |

## Quick start

```bash
cd kmeans/rust
cargo run --release --bin demo
```

Expected output:

```
Loaded 150 rows, 4 features, classes = {0, 1, 2}
k=2: inertia = 152.348, silhouette = 0.8504, iters = 4
k=3: inertia = 78.851,  silhouette = 0.7357, accuracy = 0.8933, iters = 5
k=4: inertia = 57.228,  silhouette = 0.6714, iters = 5
```

## Run the tests

```bash
cargo test --release
```

The suite covers: distance utilities, three well-separated blobs,
k=1 and k=n edge cases, monotonicity of inertia with k, deterministic
behaviour with a fixed seed, prediction after fit, and the silhouette
score for well-separated and interleaved data.

## Use it as a library

```rust
use kmeans::{KMeans, silhouette_score};
let mut m = KMeans::new(3, 300, 10, 1e-6, 0);
m.fit(&x);
println!("inertia = {}, silhouette = {}",
    m.inertia, silhouette_score(&x, &m.labels));
```

## Notes

- The xorshift64 PRNG used in `kmeans_pp` is seeded from `self.seed`,
  so results are reproducible across runs.
- `silhouette_score` is `O(n^2)` in time and memory.
- The `accuracy_from_mapping` helper in `src/bin/demo.rs` does a
  brute-force search over permutations and is intended for `k <= 7`.
  For larger `k` use the Hungarian algorithm.
