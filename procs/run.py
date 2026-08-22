"""Run penalty-contact POCR simulation (Chen 2024 Ch.2 model + Ch.3.2 fast solver)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from procs.model import OCRParams, PantographParams, POCRSystem
from procs.solvers import contact_stats, simulate_fast, simulate_standard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans", type=int, default=30)
    ap.add_argument("--elem-per-span", type=int, default=2)
    ap.add_argument("--speed", type=float, default=120.0, help="km/h")
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--kc", type=float, default=5.30e4)
    ap.add_argument("--lift", type=float, default=122.0, help="pantograph static lift (N)")
    ap.add_argument("--stagger", choices=("sine", "polyline", "none"), default="sine")
    ap.add_argument("--method", choices=("fast", "standard"), default="fast")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    sys = POCRSystem(
        OCRParams(n_span=args.spans, n_elem_per_span=args.elem_per_span, stagger=args.stagger),
        PantographParams(F_lift=args.lift),
    )
    e0 = sys.shape_find()
    y = e0[1::6]
    print(
        f"找形: 悬挂点 |y|max={np.max(np.abs(y[sys.support_nodes])):.3e} m, "
        f"跨中最低={np.min(y)*1e3:.2f} mm, DOF={sys.ndof}"
    )

    sim = simulate_fast if args.method == "fast" else simulate_standard
    res = sim(sys, v_kmh=args.speed, dt=args.dt, kc=args.kc)
    st = contact_stats(res.F, res.x, sys.ocr.span, sys.ocr.n_span, args.dt)
    print(
        f"接触力 (0–20 Hz, 中间跨): 均值={st['mean']:.2f} N  "
        f"标准差={st['std']:.2f} N  最大={st['max']:.2f} N  最小={st['min']:.2f} N"
    )

    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True)
    ax[0].plot(sys.x_nodes, y * 1e3)
    ax[0].plot(sys.x_nodes[sys.support_nodes], y[sys.support_nodes] * 1e3, "k.")
    ax[0].set_ylabel("y (mm)")
    ax[0].set_title("OCR initial equilibrium (after form-finding)")
    ax[1].plot(sys.x_nodes, e0[2::6] * 1e3)
    ax[1].set_ylabel("stagger z (mm)")
    ax[2].plot(res.x, st["F_filt"])
    ax[2].set_xlabel("x (m)")
    ax[2].set_ylabel("contact force (N)")
    ax[2].set_title(f"{args.method}  {args.speed:.0f} km/h  kc={args.kc:.2e}")
    fig.savefig(args.out / "penalty_sim.png", dpi=140)
    np.savez(args.out / "penalty_sim.npz", t=res.t, x=res.x, F=res.F, F_filt=st["F_filt"], y_p=res.y_p, y_cw=res.y_cw)
    print(f"写出 {args.out / 'penalty_sim.png'}")


if __name__ == "__main__":
    main()
