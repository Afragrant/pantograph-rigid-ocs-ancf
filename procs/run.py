"""Run penalty-contact POCR simulation."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from procs.model import OCR_PRESETS, PANTOGRAPH_PRESETS, POCRSystem
from procs.solvers import contact_stats, simulate_fast, simulate_standard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ocr', type=int, choices=OCR_PRESETS, default=2)
    ap.add_argument('--pan', type=int, choices=PANTOGRAPH_PRESETS, default=3, help='1=DSA380, 2=DSA250, 3=TSG18F')
    ap.add_argument('--spans', type=int)
    ap.add_argument('--elem-per-span', type=int)
    ap.add_argument('--speed', type=float, default=120.0, help='km/h')
    ap.add_argument('--dt', type=float, default=1e-4)
    ap.add_argument('--kc', type=float, default=82300.0)
    ap.add_argument('--lift', type=float, help='override pantograph static lift (N)')
    ap.add_argument('--stagger', choices=('sine', 'polyline', 'none'))
    ap.add_argument('--method', choices=('fast', 'standard'), default='fast')
    ap.add_argument('--out', type=Path, default=Path('results'))
    args = ap.parse_args()

    ocr = OCR_PRESETS[args.ocr]
    pan = PANTOGRAPH_PRESETS[args.pan]
    sys = POCRSystem(
        replace(
            ocr,
            n_span=args.spans if args.spans is not None else ocr.n_span,
            n_elem_per_span=args.elem_per_span if args.elem_per_span is not None else ocr.n_elem_per_span,
            stagger=args.stagger if args.stagger is not None else ocr.stagger,
        ),
        replace(pan, F_lift=args.lift if args.lift is not None else pan.F_lift),
    )
    e0 = sys.shape_find()
    y = e0[1::6]
    print(
        f'找形: 悬挂点 |y|max={np.max(np.abs(y[sys.support_nodes])):.3e} m, '
        f'跨中最低={np.min(y) * 1e3:.2f} mm, DOF={sys.ndof}'
    )

    sim = simulate_fast if args.method == 'fast' else simulate_standard
    res = sim(sys, v_kmh=args.speed, dt=args.dt, kc=args.kc)
    st = contact_stats(res.F, res.x, sys.ocr.span, sys.ocr.n_span, args.dt)
    for section, label in (('full', '全段'), ('stable', '稳定段')):
        for kind, filter_label in (('raw', '未滤波'), ('filtered', '0–20 Hz 滤波')):
            s = st[section][kind]
            print(
                f'接触力 ({label}, {filter_label}): 均值={s["mean"]:.2f} N  '
                f'标准差={s["std"]:.2f} N  最大={s["max"]:.2f} N  最小={s["min"]:.2f} N'
            )

    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(3, 2, figsize=(12, 8), constrained_layout=True)
    for j, (mask, title) in enumerate(
        ((np.ones_like(res.x, dtype=bool), 'Full section'), (st['stable_mask'], 'Stable section'))
    ):
        ax[0, j].plot(res.x[mask], res.F[mask], alpha=0.35, label='unfiltered')
        ax[0, j].plot(res.x[mask], st['F_filt'][mask], label='0–20 Hz')
        ax[0, j].set_title(title)
        ax[0, j].set_ylabel('contact force (N)')
        ax[0, j].legend()
        ax[1, j].plot(res.x[mask], res.y_p[mask] * 1e3)
        ax[1, j].set_ylabel('pan-head y (mm)')
        ax[2, j].plot(res.x[mask], res.y_cw[mask] * 1e3)
        ax[2, j].set_ylabel('OCR y (mm)')
        ax[2, j].set_xlabel('x (m)')
    fig.savefig(args.out / 'penalty_sim.png', dpi=140)
    m = st['stable_mask']
    np.savez(
        args.out / 'penalty_sim.npz',
        t=res.t,
        x=res.x,
        F=res.F,
        F_filt=st['F_filt'],
        y_p=res.y_p,
        y_cw=res.y_cw,
        t_stable=res.t[m],
        x_stable=res.x[m],
        F_stable=res.F[m],
        F_filt_stable=st['F_filt'][m],
        y_p_stable=res.y_p[m],
        y_cw_stable=res.y_cw[m],
    )
    print(f'写出 {args.out / "penalty_sim.png"} 和 {args.out / "penalty_sim.npz"}')


if __name__ == '__main__':
    main()
