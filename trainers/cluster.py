# Behavioral clustering: JSONL rows -> k-means sweep + hierarchy + export.
# Usage: ../.venv-m3/bin/python cluster.py --in /tmp/cluster_runs.jsonl --out /tmp/clusters
# Writes: <out>.json (centroids/scales/names), <out>_profiles.txt, PNGs if matplotlib.
import argparse
import json

import numpy as np


def load_rows(path):
    feats, meta = [], []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            s = d["st"]
            plays = max(1, s["plays"])
            follows = max(0, s["plays"] - s["leads"])
            feats.append([
                s["passes"] / max(1, s["passes"] + follows),   # pass rate
                s["five_leads"] / max(1, s["leads"]),           # five-lead rate
                s["pairs"] / plays,                            # pair rate
                s["triples"] / plays,                          # triple rate
                s["twos"] / plays,                             # 2-spend rate
                s["shed"] / max(1, s["passes"] + s["plays"]),  # tempo
            ])
            meta.append((d["agent"], d["won"]))
    names = ["pass_rate", "five_lead", "pair_rate", "triple_rate", "two_rate", "tempo"]
    return np.array(feats), meta, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    X, meta, names = load_rows(a.inp)
    print(f"rows={len(X)}, agents={sorted(set(m[0] for m in meta))}")
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)

    print("\n== k sweep (elbow + silhouette) ==")
    inertias, sils = {}, {}
    for k in range(2, 13):
        km = KMeans(n_clusters=k, n_init=20, random_state=a.seed).fit(Z)
        inertias[k] = km.inertia_
        sils[k] = silhouette_score(Z, km.labels_) if k < len(Z) else float("nan")
        print(f"k={k:2d} inertia={km.inertia_:12.0f} silhouette={sils[k]:.3f}")

    print("\n== split-half stability (ARI vs own clustering; higher=better) ==")
    rng = np.random.RandomState(a.seed)
    idx = rng.permutation(len(Z))
    h1, h2 = idx[: len(Z) // 2], idx[len(Z) // 2:]
    for k in [4, 6, 8, 10]:
        k1 = KMeans(n_clusters=k, n_init=10, random_state=1).fit(Z[h1])
        l2 = KMeans(n_clusters=k, n_init=10, random_state=2).fit_predict(Z[h2])
        # Assign half2 points to half1 centroids; ARI is permutation-invariant.
        d = ((Z[h2][:, None, :] - k1.cluster_centers_[None, :, :]) ** 2).sum(-1)
        pred = d.argmin(1)
        print(f"k={k:2d} split-half ARI={adjusted_rand_score(l2, pred):.3f}")

    k = a.k
    km = KMeans(n_clusters=k, n_init=50, random_state=a.seed).fit(Z)
    lab = km.labels_
    cents = scaler.inverse_transform(km.cluster_centers_)

    print(f"\n== k={k} profiles (original units) ==")
    sizes = []
    for i in range(k):
        m = lab == i
        sizes.append(m.sum())
        ag = {}
        for j in np.where(m)[0]:
            a0 = meta[j][0]
            ag[a0] = ag.get(a0, 0) + 1
        top = sorted(ag.items(), key=lambda kv: -kv[1])[:3]
        prof = ", ".join(f"{n}={cents[i, j]:.3f}" for j, n in enumerate(names))
        print(f"C{i} n={m.sum():5d} ({m.mean() * 100:4.1f}%) | {prof} | top agents: {top}")

    # hierarchical view: Ward linkage order + merge distances
    from scipy.cluster.hierarchy import linkage
    Lk = linkage(Z[:8000] if len(Z) > 8000 else Z, method="ward")
    print("\n== hierarchy (first 10 merges: dist, size) ==")
    n0 = len(Lk)
    for r in Lk[-10:]:
        print(f"  merge clusters {int(r[0])}/{int(r[1])} dist={r[2]:.2f} size={int(r[3])}")

    exp = {
        "k": k,
        "features": names,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "centroids": cents.tolist(),
        "sizes": [int(x) for x in sizes],
        "silhouette": {str(kk): float(v) for kk, v in sils.items()},
    }
    with open(a.out + ".json", "w") as f:
        json.dump(exp, f)
    print("\nwrote", a.out + ".json")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.cluster.hierarchy import dendrogram
        fig, ax = plt.subplots(2, 1, figsize=(10, 8))
        ks = sorted(inertias)
        ax[0].plot(ks, [inertias[k] for k in ks], "o-")
        ax[0].set_title("elbow (inertia vs k)")
        ax[1].plot(ks, [sils[k] for k in ks], "o-")
        ax[1].set_title("silhouette vs k")
        fig.tight_layout()
        fig.savefig(a.out + "_k.png")
        fig2, ax2 = plt.subplots(figsize=(12, 5))
        dendrogram(Lk, truncate_mode="level", p=4, ax=ax2)
        ax2.set_title("Ward hierarchy (truncated)")
        fig2.tight_layout()
        fig2.savefig(a.out + "_dendro.png")
        print("wrote PNGs")
    except Exception as e:
        print("plots skipped:", e)


if __name__ == "__main__":
    main()
