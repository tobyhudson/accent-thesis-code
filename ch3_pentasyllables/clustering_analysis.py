# wordshape_kmeans_report_with_recs.py
import os, glob, math, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

print("=== WORD-SHAPE KMEANS — RAW5 + SHAPE5, Sil/CH/DB, PDF + RECOMMENDATIONS ===")

# -------- CONFIG (tweak if needed) --------
K_RANGE = range(2, 4)                 # evaluate k = 2..3 (sensible for 20 words)
PATTERN = "*_long.csv"                # your long-format files (word/syllable/value)
OUTPUT_DIR = "cluster_outputs"
OUTPUT_PDF = os.path.join(OUTPUT_DIR, "wordshape_report_RAW5_and_SHAPE5_eval.pdf")
N_INIT = 48                           # k-means restarts for stability
MAX_ITER = 200
RANDOM_SEED = 42
MIN_CLUSTER_SIZE = 5                  # every cluster must have >= this many words to recommend split
SIL_GOOD = 0.20                       # silhouette threshold to recommend split
os.makedirs(OUTPUT_DIR, exist_ok=True)
rng = np.random.default_rng(RANDOM_SEED)
random.seed(RANDOM_SEED)
# ------------------------------------------

def coerce_numeric(s: pd.Series) -> pd.Series:
    a = pd.to_numeric(s, errors="coerce")
    if a.notna().any():
        return a
    return pd.to_numeric(s.astype(str).str.replace(r"(?<=\d),(?=\d)", ".", regex=True), errors="coerce")

def find_cols(df: pd.DataFrame):
    cols = {c.lower().strip(): c for c in df.columns}
    id_col = next((cols[k] for k in ("word","id","item","series") if k in cols), df.columns[0])
    syl_col = next(
        (cols[k] for k in ("syllable","syl","s") if k in cols),
        next((c for c in df.columns if "syl" in c.lower() or "syll" in c.lower()), df.columns[1])
    )
    val_col = next((cols[k] for k in ("value","duration","intensity","f0") if k in cols), df.columns[-1])
    return id_col, syl_col, val_col

def pivot_to_word_matrix(df: pd.DataFrame):
    id_col, syl_col, val_col = find_cols(df)
    df2 = df.copy()
    df2[syl_col] = df2[syl_col].astype(str).str.extract(r"(\d+)", expand=False).astype(float)
    df2[val_col] = coerce_numeric(df2[val_col])
    pv = df2.pivot_table(index=id_col, columns=syl_col, values=val_col, aggfunc="mean")
    pv = pv.reindex(sorted(pv.columns), axis=1)
    pv = pv.dropna(axis=0, how="any")  # keep only words with all syllables present
    return pv  # (n_words, 5)

def zscore_rows(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd==0] = 1.0
    return (X - mu) / sd

# ---------- k-means (no sklearn) ----------
def kmeans_pp_init(X, k, rng):
    n, d = X.shape
    C = np.empty((k, d), float)
    idx0 = rng.integers(0, n)
    C[0] = X[idx0]
    D2 = np.sum((X - C[0])**2, axis=1)
    for j in range(1, k):
        probs = D2 / (D2.sum() if D2.sum() > 0 else 1.0)
        idx = rng.choice(n, p=probs)
        C[j] = X[idx]
        D2 = np.minimum(D2, np.sum((X - C[j])**2, axis=1))
    return C

def kmeans_nd(X, k, n_init=10, max_iter=100, rng=None):
    n, d = X.shape
    rng_local = rng or np.random.default_rng()
    best_inertia = np.inf
    best_labels = None
    best_centroids = None
    for _ in range(n_init):
        C = kmeans_pp_init(X, k, rng_local)
        labels = np.zeros(n, dtype=int)
        for _it in range(max_iter):
            d2 = np.sum((X[:, None, :] - C[None, :, :])**2, axis=2)  # (n,k)
            new_labels = np.argmin(d2, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                if mask.any():
                    C[j] = X[mask].mean(axis=0)
                else:
                    C[j] = X[rng_local.integers(0, n)]
        inertia = float(np.sum((X - C[labels])**2))
        if inertia < best_inertia:
            best_inertia, best_labels, best_centroids = inertia, labels.copy(), C.copy()
    # order centroids by mean (proxy of first PC) and relabel for readability
    order = np.argsort(best_centroids.mean(axis=1))
    relab = np.zeros_like(order)
    relab[order] = np.arange(k)
    return relab[best_labels], best_centroids[order], best_inertia

# ---------- distances & indices ----------
def pairwise_dist(X):
    G = X @ X.T
    sq = np.sum(X*X, axis=1, keepdims=True)
    D2 = sq + sq.T - 2*G
    np.maximum(D2, 0, out=D2)
    return np.sqrt(D2, dtype=float)

def silhouette_precomputed(D, labels):
    n = D.shape[0]
    labs = np.asarray(labels)
    uniq = np.unique(labs)
    if any((labs==c).sum()<2 for c in uniq):
        return np.nan
    a = np.empty(n, float); b = np.empty(n, float)
    for i in range(n):
        li = labs[i]
        same = np.where(labs==li)[0]
        a[i] = np.sum(D[i, same]) / (same.size - 1)
        b[i] = np.min([np.mean(D[i, labs==c]) for c in uniq if c!=li])
    s = (b - a) / np.maximum(a, b)
    if not np.isfinite(s).any():
        return np.nan
    return float(np.nanmean(s))

def ch_index(X, labels, cents):
    X = np.asarray(X, float); labs = np.asarray(labels)
    n, d = X.shape
    k = len(np.unique(labs))
    if k < 2 or n <= k:
        return np.nan
    overall = X.mean(axis=0)
    W = 0.0
    for j in range(k):
        mask = labs==j
        if mask.any():
            diff = X[mask] - cents[j]
            W += float(np.sum(diff*diff))
    B = 0.0
    for j in range(k):
        nj = int(np.sum(labs==j))
        diff = (cents[j] - overall)
        B += nj * float(np.sum(diff*diff))
    if W <= 0.0:
        return float('inf')
    return (B / (k - 1)) / (W / (n - k))

def db_index(X, labels, cents):
    X = np.asarray(X, float); labs = np.asarray(labels)
    k = len(np.unique(labs))
    if k < 2:
        return np.nan
    S = np.zeros(k, float)
    for i in range(k):
        mask = labs==i
        if mask.sum() < 2:
            return np.nan
        S[i] = float(np.mean(np.linalg.norm(X[mask]-cents[i], axis=1)))
    M = np.linalg.norm(cents[:,None,:]-cents[None,:,:], axis=2) + 1e-12
    R = (S[:,None] + S[None,:]) / M
    np.fill_diagonal(R, -np.inf)
    D = np.max(R, axis=1)
    return float(np.mean(D))

def majority_vote(*k_list):
    votes = {}
    for k in k_list:
        if k is None:
            continue
        votes[k] = votes.get(k, 0) + 1
    if not votes:
        return None
    maxv = max(votes.values())
    cands = [k for k,v in votes.items() if v==maxv]
    return min(cands)

# ---------- plotting ----------
def plot_mean_shapes(ax, X, labels, title):
    labs = np.asarray(labels)
    uniq = np.unique(labs)
    for j in uniq:
        mask = labs==j
        grp = X[mask]
        m = grp.mean(axis=0); s = grp.std(axis=0)
        x = np.arange(1, X.shape[1]+1)
        ax.plot(x, m, marker="o", label=f"c{j+1} (n={mask.sum()})")
        ax.fill_between(x, m-s, m+s, alpha=0.15)
    ax.set_xticks(np.arange(1, X.shape[1]+1))
    ax.set_xlabel("Syllable"); ax.set_ylabel("Value")
    ax.set_title(title); ax.legend(fontsize=8, frameon=False)

def heatmap_by_cluster(ax, X, labels, title):
    labs = np.asarray(labels)
    order = np.argsort(labs)
    im = ax.imshow(X[order], aspect="auto", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Syllable"); ax.set_ylabel("Words (by cluster)")
    ax.set_xticks(np.arange(X.shape[1])); ax.set_xticklabels(np.arange(1, X.shape[1]+1))
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Value", rotation=90)

# ---------- recommendation ----------
def make_recommendation(overall_k, sizes, sil):
    if overall_k is None:
        return "Pool as one group (no robust multi-cluster structure)."
    if sizes is None or any(s < MIN_CLUSTER_SIZE for s in sizes):
        return f"Inconclusive: clusters too small (min size < {MIN_CLUSTER_SIZE}); prefer pooling."
    if sil is not None and not math.isnan(sil) and sil >= SIL_GOOD:
        return f"Split into {overall_k} shapes (sufficient separation; silhouette ≥ {SIL_GOOD})."
    return "Inconclusive: weak separation; consider pooling unless theory motivates a split."

# ---------- per-dataset analysis ----------
def analyze_matrix(X, title_stub, pdf, results_rows, best_rows, mode_label):
    n, d = X.shape
    if n < 3:
        fig, ax = plt.subplots(figsize=(8,3)); ax.axis("off")
        ax.text(0.5, 0.5, "Too few words for clustering", ha="center")
        pdf.savefig(fig); plt.close(fig)
        return None

    D = pairwise_dist(X)
    sils, chs, dbs, per_k = [], [], [], []

    for k in K_RANGE:
        if k >= n:
            sils.append(np.nan); chs.append(np.nan); dbs.append(np.nan)
            continue
        labels, cents, _ = kmeans_nd(X, k, n_init=N_INIT, max_iter=MAX_ITER, rng=rng)
        sil = silhouette_precomputed(D, labels)
        chv = ch_index(X, labels, cents)
        dbv = db_index(X, labels, cents)
        per_k.append((k, sil, chv, dbv, cents, labels))
        sizes = [int(np.sum(labels==j)) for j in range(k)]
        sils.append(sil); chs.append(chv); dbs.append(dbv)
        results_rows.append({
            "file": title_stub, "mode": mode_label, "n_words": n,
            "k": k,
            "silhouette": None if (isinstance(sil,float) and math.isnan(sil)) else float(sil),
            "calinski_harabasz": None if (not np.isfinite(chv)) else float(chv),
            "davies_bouldin": None if (not np.isfinite(dbv)) else float(dbv),
            "cluster_sizes": str(sizes)
        })

    # Best by metric
    best_k_sil = max([(k,s) for k,s in zip(K_RANGE, sils) if isinstance(s,float) and not math.isnan(s)],
                     key=lambda t:(t[1], -t[0]), default=(None,None))[0]
    best_k_ch  = max([(k,c) for k,c in zip(K_RANGE, chs) if np.isfinite(c)],
                     key=lambda t:(t[1], -t[0]), default=(None,None))[0]
    best_k_db  = min([(k,d) for k,d in zip(K_RANGE, dbs) if np.isfinite(d)],
                     key=lambda t:(t[1], t[0]), default=(None,None))[0]
    overall_k  = majority_vote(best_k_sil, best_k_ch, best_k_db)

    # Choose solution to visualise (prefer overall; else silhouette)
    chosen = None
    if overall_k is not None:
        chosen = next((row for row in per_k if row[0]==overall_k), None)
    if chosen is None and best_k_sil is not None:
        chosen = next((row for row in per_k if row[0]==best_k_sil), None)

    # 2x2 page: indices + mean shapes
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ks = list(K_RANGE)
    axes[0,0].plot(ks, sils, marker="o"); axes[0,0].set_title(f"{title_stub} [{mode_label}] — Silhouette")
    axes[0,0].set_xlabel("k"); axes[0,0].set_ylabel("Sil"); axes[0,0].grid(True, alpha=0.3)
    axes[0,1].plot(ks, chs, marker="o"); axes[0,1].set_title("Calinski–Harabasz (↑ better)")
    axes[0,1].set_xlabel("k"); axes[0,1].set_ylabel("CH"); axes[0,1].grid(True, alpha=0.3)
    axes[1,0].plot(ks, dbs, marker="o"); axes[1,0].set_title("Davies–Bouldin (↓ better)")
    axes[1,0].set_xlabel("k"); axes[1,0].set_ylabel("DB"); axes[1,0].grid(True, alpha=0.3)

    rec_text = "No valid clusters/indices."
    if chosen is not None:
        ck, csil, cch, cdb, cents, labels = chosen
        plot_mean_shapes(axes[1,1], X, labels, title=f"Best view k={ck}")
        sizes = [int(np.sum(labels==j)) for j in range(ck)]
        rec_text = (f"Best k by: Sil={best_k_sil}, CH={best_k_ch}, DB={best_k_db} ⇒ Overall={overall_k}\n"
                    f"Recommendation: {make_recommendation(overall_k, sizes, csil)}")
    else:
        axes[1,1].text(0.5, 0.5, "No valid clusters/indices", ha="center")

    fig.tight_layout(); plt.subplots_adjust(top=0.90)
    fig.suptitle(rec_text, y=1.02, fontsize=10)
    pdf.savefig(fig); plt.close(fig)

    # Heatmap page
    if chosen is not None:
        _, _, _, _, _, labels = chosen
        fig2, ax2 = plt.subplots(1,1, figsize=(8, 6))
        heatmap_by_cluster(ax2, X, labels, title=f"{title_stub} [{mode_label}] — Heatmap by cluster")
        fig2.tight_layout(); pdf.savefig(fig2); plt.close(fig2)

    # Return chosen labels for saving (use overall if available, else silhouette choice)
    if chosen is None:
        return None, None, None
    return overall_k if overall_k is not None else best_k_sil, labels, (csil if chosen else None)

def main():
    files = sorted(glob.glob(PATTERN))
    if not files:
        print(f"[WARN] no files match {PATTERN}")
        return

    results_rows = []
    best_rows = []

    with PdfPages(OUTPUT_PDF) as pdf:
        for path in files:
            base = os.path.basename(path)
            df = pd.read_csv(path)
            pv = pivot_to_word_matrix(df)  # (n_words, 5)
            if pv.shape[0] < 5:
                fig, ax = plt.subplots(figsize=(8,3)); ax.axis("off")
                ax.text(0.5, 0.5, f"{base}: too few complete words (need rows with all 5 syllables)", ha="center")
                pdf.savefig(fig); plt.close(fig)
                continue

            # RAW5
            X_raw = pv.to_numpy(float)
            print(f"\n=== {base} — RAW5 (words×5) ===  n_words={X_raw.shape[0]}")
            bestk_raw, labels_raw, sil_raw = analyze_matrix(X_raw, f"{base}", pdf, results_rows, best_rows, mode_label="RAW5")
            if labels_raw is not None:
                out = pv.copy()
                out["cluster_label_RAW5"] = pd.Series(labels_raw, index=out.index)
                out.to_csv(os.path.join(OUTPUT_DIR, f"word_clusters_RAW5_{base}"), index=True)

            # SHAPE5 (per-word z)
            X_shape = zscore_rows(X_raw)
            print(f"=== {base} — SHAPE5 (per-word z) ===  n_words={X_shape.shape[0]}")
            bestk_shape, labels_shape, sil_shape = analyze_matrix(X_shape, f"{base}", pdf, results_rows, best_rows, mode_label="SHAPE5")
            if labels_shape is not None:
                out2 = pv.copy()
                out2["cluster_label_SHAPE5"] = pd.Series(labels_shape, index=out2.index)
                out2.to_csv(os.path.join(OUTPUT_DIR, f"word_clusters_SHAPE5_{base}"), index=True)

    # Save detailed scores & best-k summaries
    pd.DataFrame(results_rows).to_csv(os.path.join(OUTPUT_DIR, "wordshape_all_scores.csv"), index=False)
    pd.DataFrame(best_rows).to_csv(os.path.join(OUTPUT_DIR, "wordshape_bestk_summary.csv"), index=False)
    print(f"\nPDF report saved to: {OUTPUT_PDF}")
    print(f"CSV summaries saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
