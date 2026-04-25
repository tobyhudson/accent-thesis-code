# network_positional_sweep_5s_all.py
import os, glob, traceback, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as op

# ---------------- CONFIG ----------------
PATTERN = "./*.csv"
EXCLUDE_SUBSTRINGS = ["_long"]
OUTPUT_DIR = "net_outputs"
MODE = "RAW5"                        # or "SHAPE5"
N_SYL = 5
ACT_VALUES = np.round(np.arange(0.1, 1.01, 0.1), 1)
OTHER_BASELINES = [0.0, 0.5, 1.0]
SEED = 42
NORMALISE_GLOBAL_MAX = True
GRID_HALFSPAN = 1.0
GRID_N = 120
FORCE_LABELS = None  # list of 20 words if you want to override labels
# ---------------------------------------

# Matplotlib defaults
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans", "Liberation Sans", "Arial Unicode MS", "FreeSans"]
plt.rcParams["axes.unicode_minus"] = True
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["figure.dpi"] = 120

rng = np.random.default_rng(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

LANG_MAP = {"CZ": "Czech", "PL": "Polish"}
MEAS_MAP = {"dur": "duration", "int": "intensity", "f0": "f0"}

def nice_title_from_filename(base: str) -> str:
    try:
        parts = base.split("-")
        lang = LANG_MAP.get(parts[0].upper(), parts[0])
        meas = MEAS_MAP.get(parts[-1].lower().replace(".csv",""), parts[-1])
        return f"{lang}: {meas}"
    except Exception:
        return base

def detect_token_column(df: pd.DataFrame):
    for name in df.columns:
        low = str(name).strip().lower()
        if low in ("token","word","id","item","series","lemma"):
            if not np.issubdtype(df[name].dtype, np.number):
                return name
    for name in df.columns:
        if not np.issubdtype(df[name].dtype, np.number):
            return name
    return None

def pick_5_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    s_cols = [c for c in df.columns if str(c).strip().lower() in ("s1","s2","s3","s4","s5")]
    if len(s_cols) == 5:
        return df[s_cols].astype(float)
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 5:
        for c in df.columns:
            if c not in num.columns:
                try:
                    df[c] = pd.to_numeric(df[c], errors="raise")
                except Exception:
                    pass
        num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 5:
        raise ValueError(f"found only {num.shape[1]} numeric columns")
    return num.iloc[:, -5:].astype(float)

def read_csv_smart(csv_path: str) -> pd.DataFrame:
    encodings = [
        "utf-8", "utf-8-sig",
        "cp1250", "iso-8859-2",
        "cp1252", "latin1",
        "utf-16", "utf-16le", "utf-16be"
    ]
    for enc in encodings:
        try:
            return pd.read_csv(csv_path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(csv_path, encoding="utf-8", errors="replace")

def load_matrix_5s(csv_path: str):
    df = read_csv_smart(csv_path)
    token_col = detect_token_column(df)
    if token_col is not None:
        labels = df[token_col].astype(str).tolist()
    else:
        labels = [f"row{i+1}" for i in range(len(df))]
    labels = [unicodedata.normalize("NFC", s) for s in labels]
    if FORCE_LABELS and len(FORCE_LABELS) == len(labels):
        labels = [unicodedata.normalize("NFC", s) for s in FORCE_LABELS]
    five = pick_5_numeric_columns(df).copy()
    arr = five.to_numpy()
    if arr.shape[1] != N_SYL:
        raise ValueError(f"expected 5 numeric syllable columns, got {arr.shape[1]}")
    if NORMALISE_GLOBAL_MAX:
        mx = np.max(arr)
        if mx > 0:
            arr = arr / mx
    return arr, labels

def shape5_rows(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - mu) / sd

# ---------- network ----------
def network_response(alpha: float, beta: float, act: np.ndarray) -> np.ndarray:
    N = len(act)
    M = np.eye(N)
    M[:-1, 1:] += -alpha * np.eye(N-1)
    M[1:, :-1] += -beta  * np.eye(N-1)
    return np.linalg.solve(M, act)

def loss(params, data, act_vec):
    alpha, beta = params
    y = network_response(alpha, beta, act_vec)
    sq = np.sum((data - y) ** 2, axis=1)
    return float(np.mean(sq ** 0.3))

def fit_alpha_beta(data: np.ndarray, act_vec: np.ndarray, x0=None):
    if x0 is None:
        x0 = np.array([0.0, 0.0], dtype=float)
    res = op.minimize(
        loss, x0, args=(data, act_vec), method="Nelder-Mead",
        options={"xatol":1e-6, "fatol":1e-8, "maxiter":3000}
    )
    return res

def metrics_for_setting(alpha: float, beta: float, act_vec: np.ndarray, data: np.ndarray):
    y = network_response(alpha, beta, act_vec)
    diff = data - y
    sum_sq = np.sum(diff**2, axis=1)
    mse = float(np.mean(sum_sq))
    rmse = float(np.sqrt(mse))
    loss_vals = sum_sq ** 0.3
    loss_val = float(np.mean(loss_vals))
    return {"loss": loss_val, "MSE": mse, "RMSE": rmse}

# ---------- plotting ----------
def _grid_edges_for_pcolor():
    step = ACT_VALUES[1] - ACT_VALUES[0]
    x_edges = np.append(ACT_VALUES, ACT_VALUES[-1] + step)
    y_edges = np.arange(1, N_SYL + 2)
    return np.meshgrid(x_edges, y_edges)

def plot_contour(ax, center_alpha, center_beta, data, act_vec, title=None):
    a_lin = np.linspace(center_alpha - GRID_HALFSPAN, center_alpha + GRID_HALFSPAN, GRID_N)
    b_lin = np.linspace(center_beta  - GRID_HALFSPAN, center_beta  + GRID_HALFSPAN, GRID_N)
    AA, BB = np.meshgrid(a_lin, b_lin)
    Z = np.empty_like(AA)
    for i in range(GRID_N):
        for j in range(GRID_N):
            Z[i, j] = loss((AA[i, j], BB[i, j]), data, act_vec)
    Z = np.log(Z)
    cf = ax.contourf(AA, BB, Z, levels=16, cmap="viridis")
    ax.plot(center_alpha, center_beta, 'r*', ms=10)
    ax.set_xlabel("alpha"); ax.set_ylabel("beta")
    if title: ax.set_title(title)
    return cf

def plot_lines(ax, data, labels, y, ylabel_suffix="", title=None, legend_outside=True):
    n = data.shape[0]
    x = np.arange(1, data.shape[1] + 1)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(n)]
    for i in range(n):
        ax.plot(x, data[i, :], "-", lw=1.2, alpha=0.9, color=colors[i], label=labels[i])
    ax.plot(x, y, "k--", lw=3, label="model trendline")
    ax.set_xticks(x)
    ax.set_xlabel("Syllable position")
    ax.set_ylabel("Value" + ylabel_suffix)
    if title: ax.set_title(title)
    if legend_outside:
        ax.legend(fontsize=8, frameon=False, loc="upper left",
                  bbox_to_anchor=(1.02, 1), borderaxespad=0.0)

def plot_heatmap_posact(heat, base, mode, nice_title, subtitle=""):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    X, Y = _grid_edges_for_pcolor()
    pcm = ax.pcolormesh(X, Y, heat, shading="auto", cmap="viridis")
    cbar = plt.colorbar(pcm, ax=ax); cbar.set_label("log10(error)")
    ax.set_xlabel("Activation value (swept per syllable)")
    ax.set_ylabel("Syllable position")
    ax.set_xticks(ACT_VALUES)
    ax.set_yticks(range(1, N_SYL + 1))
    title = f"{nice_title} — {mode} positional sweep"
    if subtitle: title += f" — {subtitle}"
    ax.set_title(title)
    fig.tight_layout()
    out_png = os.path.join(OUTPUT_DIR, f"{base}_heatmap_{mode}.png")
    fig.savefig(out_png, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"→ saved heatmap: {out_png}")

def save_pair_contour_and_trendline(base, mode, nice_title, title_suffix,
                                    data, labels, act_vec, alpha, beta, metrics, add_colorbar=True):
    y = network_response(alpha, beta, act_vec)
    ylabel_suffix = " (z)" if mode == "SHAPE5" else ""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))
    cf = plot_contour(axes[0], alpha, beta, data, act_vec,
                      title=f"{nice_title} — {mode} — {title_suffix}")
    if add_colorbar:
        cbar = plt.colorbar(cf, ax=axes[0]); cbar.set_label("log(error)")
    plot_lines(axes[1], data, labels, y, ylabel_suffix=ylabel_suffix,
               title=f"All tokens + model trendline\nloss={metrics['loss']:.3g}, MSE={metrics['MSE']:.3g}", legend_outside=True)
    fig.tight_layout(rect=[0, 0, 1, 1])
    out_png = os.path.join(OUTPUT_DIR, f"{base}_PAIR_{mode}_{title_suffix.replace(' ','_')}.png")
    fig.savefig(out_png, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"→ saved paired contour+lines: {out_png}")

def find_global_best(df: pd.DataFrame):
    return df.loc[df["error"].idxmin()]

def make_compare_heatmaps(base, mode, nice_title, heats, best_rows, other_vals):
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2), sharey=True)
    for i, (heat, best, ov) in enumerate(zip(heats, best_rows, other_vals)):
        try:
            X, Y = _grid_edges_for_pcolor()
            pcm = axes[i].pcolormesh(X, Y, heat, shading="auto", cmap="viridis")
            if i == 2:
                cbar = plt.colorbar(pcm, ax=axes[i]); cbar.set_label("log10(error)")
            axes[i].set_xlabel("Activation value")
            if i == 0: axes[i].set_ylabel("Syllable position")
            axes[i].set_xticks(ACT_VALUES); axes[i].set_yticks(range(1, N_SYL + 1))
            axes[i].set_title(f"others={ov}")
            pos_best = int(best["position"]); act_best = float(best["activation"])
            alpha_best = float(best["alpha"]); beta_best = float(best["beta"])
            loss_best = best.get("loss_best", np.nan); mse_best = best.get("MSE_best", np.nan)
            axes[i].plot(act_best, pos_best, "o", ms=9, mfc="none", mec="k")
            axes[i].text(0.0, -0.22,
                         f"pos{pos_best}, a={act_best:.1f}; α={alpha_best:.2f}, β={beta_best:.2f}, loss={loss_best:.3g}, MSE={mse_best:.3g}",
                         transform=axes[i].transAxes, fontsize=9, va="top",
                         bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#999"))
        except Exception:
            traceback.print_exc()
    fig.suptitle(f"Comparison — {nice_title} — {mode}", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    out_png = os.path.join(OUTPUT_DIR, f"{base}_COMPARE_heatmaps_{mode}.png")
    fig.savefig(out_png, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"→ saved comparison heatmaps: {out_png}")

def make_compare_trendlines(base, mode, nice_title, data, labels, best_rows, other_vals):
    x = np.arange(1, data.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(12.5, 6.0))
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(data.shape[0])]
    for i in range(data.shape[0]):
        ax.plot(x, data[i, :], "-", lw=1.0, alpha=0.7, color=colors[i], label=labels[i] if i == 0 else None)
    styles = {0.0: ("k--", "others=0.0"), 0.5: ("r-.", "others=0.5"), 1.0: ("b-", "others=1.0")}
    for ov, row in zip(other_vals, best_rows):
        act = np.full(N_SYL, ov, float)
        pos_best = int(row["position"]); act_best = float(row["activation"])
        alpha_best = float(row["alpha"]); beta_best = float(row["beta"])
        act[pos_best - 1] = act_best
        y = network_response(alpha_best, beta_best, act)
        metrics = metrics_for_setting(alpha_best, beta_best, act, data)
        style, label = styles.get(ov, ("k--", f"others={ov}"))
        ax.plot(x, y, style, lw=3, label=f"{label}: pos{pos_best}, a={act_best:.1f}, MSE={metrics['MSE']:.3g}")
    ax.set_xticks(x); ax.set_xlabel("Syllable position")
    ax.set_ylabel("Value" + (" (z)" if mode=="SHAPE5" else ""))
    ax.set_title(f"Comparison — {nice_title} — {mode}")
    ax.legend(fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    out_png = os.path.join(OUTPUT_DIR, f"{base}_COMPARE_trendlines_{mode}.png")
    fig.savefig(out_png, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"→ saved comparison trendlines: {out_png}")

# ---------- run one file ----------
def run_file(path: str, mode: str):
    base = os.path.basename(path).rsplit(".", 1)[0]
    nice_title = nice_title_from_filename(base)
    print(f"\n=== {base} ===")
    data, labels = load_matrix_5s(path)
    if mode.upper() == "SHAPE5":
        data = shape5_rows(data)

    heats, best_rows = [], []

    for other_val in OTHER_BASELINES:
        try:
            print(f"--- Running with other syllables fixed at {other_val} ---")
            suffix = f"baseline{other_val:.1f}"

            # sweep (vary one position's activation; others fixed at other_val)
            heat = np.empty((N_SYL, len(ACT_VALUES)), float)
            rows = []
            x0 = np.array([0.0, 0.0], dtype=float)
            for pos in range(N_SYL):
                for j, a in enumerate(ACT_VALUES):
                    act = np.full(N_SYL, other_val, float); act[pos] = float(a)
                    res = fit_alpha_beta(data, act, x0=x0)
                    alpha, beta = res.x
                    err_val = loss(res.x, data, act)
                    loge = np.log10(err_val) if err_val > 1e-300 else -np.inf
                    heat[pos, j] = loge
                    rows.append({"file": base, "mode": mode.upper(), "other_val": other_val,
                                 "position": pos+1, "activation": float(a),
                                 "alpha": float(alpha), "beta": float(beta),
                                 "error": float(err_val), "log10_error": float(loge)})
                    x0 = res.x.copy()

            # save sweep CSV + per-baseline heatmap
            df = pd.DataFrame(rows)
            sweep_csv = os.path.join(OUTPUT_DIR, f"{base}_sweep_{mode.upper()}_{suffix}.csv")
            df.to_csv(sweep_csv, index=False, encoding="utf-8")
            print(f"→ saved sweep table: {sweep_csv}")
            plot_heatmap_posact(heat, base + f"_{suffix}", mode.upper(), nice_title, subtitle=f"others={other_val}")

            # global best for this baseline
            best = find_global_best(df)
            pos_best = int(best["position"])
            act_best = float(best["activation"])
            alpha_best = float(best["alpha"])
            beta_best = float(best["beta"])
            act_best_all = np.full(N_SYL, other_val, float)
            act_best_all[pos_best - 1] = act_best
            best_metrics = metrics_for_setting(alpha_best, beta_best, act_best_all, data)
            best = best.copy()
            best["loss_best"] = best_metrics["loss"]; best["MSE_best"] = best_metrics["MSE"]; best["RMSE_best"] = best_metrics["RMSE"]
            best_rows.append(best)
            heats.append(heat.copy())

            # paired BEST figure
            save_pair_contour_and_trendline(
                base + f"_{suffix}", mode.upper(), nice_title,
                f"Best pos{pos_best}, a={act_best:.1f}",
                data, labels, act_best_all, alpha_best, beta_best, best_metrics, add_colorbar=True
            )

            # paired BASELINE-ALL-POSITIONS (act = [other_val]*5)
            act_all = np.full(N_SYL, other_val, float)
            res0 = fit_alpha_beta(data, act_all, x0=np.array([0.0, 0.0]))
            a0, b0 = float(res0.x[0]), float(res0.x[1])
            met0 = metrics_for_setting(a0, b0, act_all, data)
            save_pair_contour_and_trendline(
                base + f"_{suffix}", mode.upper(), nice_title,
                "all_positions", data, labels, act_all, a0, b0, met0, add_colorbar=True
            )

            # paired PER-POSITION best (for this baseline)
            for pos in range(1, N_SYL + 1):
                df_pos = df[df["position"] == pos]
                row_best = df_pos.loc[df_pos["error"].idxmin()]
                a_best = float(row_best["activation"])
                alpha_b = float(row_best["alpha"])
                beta_b = float(row_best["beta"])
                act_pos_best = np.full(N_SYL, other_val, float)
                act_pos_best[pos - 1] = a_best
                met_pos = metrics_for_setting(alpha_b, beta_b, act_pos_best, data)
                title_suffix = f"pos{pos}_act{a_best:.1f}"
                save_pair_contour_and_trendline(
                    base + f"_{suffix}", mode.upper(), nice_title,
                    title_suffix, data, labels, act_pos_best, alpha_b, beta_b, met_pos, add_colorbar=False
                )

        except Exception:
            traceback.print_exc()
            print(f"[WARN] Skipping remaining artifacts for baseline={other_val} due to the above error.")

    # combined comparison figures across baselines
    try:
        make_compare_heatmaps(base, mode.upper(), nice_title, heats, best_rows, OTHER_BASELINES)
        make_compare_trendlines(base, mode.upper(), nice_title, data, labels, best_rows, OTHER_BASELINES)
    except Exception:
        traceback.print_exc()

    # compact CSV summary (one row per baseline)
    try:
        rows = []
        for ov, b in zip(OTHER_BASELINES, best_rows):
            rows.append({
                "others_baseline": ov,
                "position": int(b["position"]),
                "activation": float(b["activation"]),
                "alpha": float(b["alpha"]),
                "beta": float(b["beta"]),
                "loss": float(b.get("loss_best", np.nan)),
                "MSE": float(b.get("MSE_best", np.nan)),
                "RMSE": float(b.get("RMSE_best", np.nan)),
            })
        out_csv = os.path.join(OUTPUT_DIR, f"{base}_COMPARE_summary_{mode.upper()}.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
        print(f"→ saved comparison summary: {out_csv}")
    except Exception:
        traceback.print_exc()

# ---------- main ----------
def main():
    files = sorted(glob.glob(PATTERN))
    files = [f for f in files if not any(tag in os.path.basename(f) for tag in EXCLUDE_SUBSTRINGS)]
    print("Matched files:")
    for f in files:
        print(" -", f)
    if not files:
        print("No files matched. Adjust PATTERN or EXCLUDE_SUBSTRINGS.")
        return
    for f in files:
        try:
            run_file(f, MODE)
        except Exception:
            traceback.print_exc()
            print(f"[SKIP] {f}")

if __name__ == "__main__":
    main()
