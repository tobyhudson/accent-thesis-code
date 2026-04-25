# prosody_3D_and_lines.py
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D plots)

# ---------- Core network ----------
def network_response(alpha: float, beta: float, act: np.ndarray) -> np.ndarray:
    """
    Solve y from (I - α Lf - β Lb) y = act  for a 5-syllable word.
    """
    N = len(act)
    M = np.eye(N)
    M[:-1, 1:] += -alpha * np.eye(N-1)  # forward coupling
    M[1:, :-1] += -beta  * np.eye(N-1)  # backward coupling
    return np.linalg.solve(M, act)

def activation_vector_5(pos: int, act_val: float, baseline: float = 0.0) -> np.ndarray:
    a = np.full(5, baseline, dtype=float)
    a[pos-1] = float(act_val)
    return a

def features_from_latent(y, sD=1.0, cD=0.0, sI=1.0, cI=0.0, sF=1.0, cF=0.0):
    D = sD * y + cD
    I = sI * y + cI
    F = sF * y + cF
    return D, I, F

# ---------- Your unified archetypes (baseline = 0.0) ----------
LANG_CZ_INITIAL = dict(name="Czech – initial", alpha=-0.1935, beta=1.4085, pos=1, act=0.45, baseline=0.0)
LANG_CZ_FINAL   = dict(name="Czech – final",   alpha= 0.9935, beta=0.0505, pos=5, act=0.70, baseline=0.0)

LANG_PL_PENULT  = dict(name="Polish – penult", alpha= 0.9720, beta=-0.0960, pos=4, act=0.70, baseline=0.0)
LANG_PL_INITIAL = dict(name="Polish – initial",alpha=-0.1250, beta=1.0670, pos=1, act=0.90, baseline=0.0)

# Optional: per-feature scales/offsets (fill if you have them; else leave None)
# Example format:
# SCALES = {
#   "Czech – final": dict(sD=1.0,cD=0.0, sI=1.2,cI=0.0, sF=0.8,cF=0.0),
#   "Polish – penult": dict(sD=..., cD=..., sI=..., cI=..., sF=..., cF=...),
# }
SCALES = {}

# ---------- Plotting ----------
def plot_3D_and_lines(lang_dict, outdir="prosody_outputs"):
    os.makedirs(outdir, exist_ok=True)
    name = lang_dict["name"]
    alpha, beta, pos, act, baseline = (lang_dict[k] for k in ["alpha","beta","pos","act","baseline"])

    # Latent contour
    a_vec = activation_vector_5(pos, act, baseline=baseline)
    y = network_response(alpha, beta, a_vec)

    # Map to D/I/F
    sc = SCALES.get(name, {})
    D, I, F = features_from_latent(
        y,
        sc.get("sD",1.0), sc.get("cD",0.0),
        sc.get("sI",1.0), sc.get("cI",0.0),
        sc.get("sF",1.0), sc.get("cF",0.0),
    )

    # Build figure
    fig = plt.figure(figsize=(12.5, 5.5))
    # LEFT: 3D surface
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')
    sylls = np.arange(1, 6)
    feats = ['Duration','Intensity','F0']
    Yind, Xs = np.meshgrid(np.arange(3), sylls)     # Yind: feature index 0..2, Xs: syllable 1..5
    Z = np.vstack([D, I, F]).T                      # (5,3)
    surf = ax3d.plot_surface(Xs, Yind, Z, cmap='viridis', alpha=0.85, linewidth=0)
    ax3d.set_xticks(sylls); ax3d.set_xticklabels([f"S{i}" for i in sylls])
    ax3d.set_yticks(range(3)); ax3d.set_yticklabels(feats)
    ax3d.set_zlabel("Value")
    ax3d.set_title(f"{name}\n3D prosody surface")
    fig.colorbar(surf, ax=ax3d, shrink=0.6, pad=0.1)

    # RIGHT: overlaid line plot
    ax = fig.add_subplot(1, 2, 2)
    ax.plot(sylls, D, '-o', label='Duration', linewidth=2)
    ax.plot(sylls, I, '-o', label='Intensity', linewidth=2)
    ax.plot(sylls, F, '-o', label='F0', linewidth=2)
    ax.set_xlabel("Syllable position")
    ax.set_ylabel("Value")
    ax.set_xticks(sylls)
    ax.set_title(f"{name}\nOverlaid cue trajectories")
    ax.legend(frameon=False)

    fig.suptitle(f"{name}  |  α={alpha:.3f}, β={beta:.3f}, pos={pos}, act={act:.2f}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    safe = name.lower().replace(" – ", "_").replace(" ", "_").replace("—","-")
    outpath = os.path.join(outdir, f"{safe}_3D_and_lines.png")
    fig.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")

if __name__ == "__main__":
    for L in [LANG_CZ_INITIAL, LANG_CZ_FINAL, LANG_PL_PENULT, LANG_PL_INITIAL]:
        plot_3D_and_lines(L)
