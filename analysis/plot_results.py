"""Figures of the excited-state analysis that replace the tables of the note.

    python3 plot_results.py methods 25        R_n from plateau and excited-state fit on all ensembles
    python3 plot_results.py flow cB211        R_n against t/t0 on one ensemble, both methods
    python3 plot_results.py gaps cB211        fitted Delta_1, Delta_2 against t/t0
    python3 plot_results.py cut cB211         R_inf against the cut factor c
    python3 plot_results.py cross 25          APAP minus (APAP+APP)/2 at the largest t_s, against n
    python3 plot_results.py outer 25          R_inf without and with the outer arc

Reads the pickles of main.py (both branches) and of misc/excited_cut_scan.py, misc/cross_term_check.py
and misc/excited_outer_check.py, and writes figures/main/results/*.pdf.
"""
import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import fit_three_excited as fx
import funcs as tp
import inputs

CODE = Path(__file__).resolve().parent.parent
OUT = CODE / 'figures/main/results'
STD = ['cA211', 'cB211', 'cC211', 'cD211']
EXT = ['cA211', 'cB211', 'cC211']
HADRONS = ['pion', 'kaon', 'kaon_s']
LABEL = {'pion': r'$\pi$', 'kaon': r'$K_u$', 'kaon_s': r'$K_s$'}
SPACING = {'cA211': 0.09076, 'cB211': 0.07957, 'cC211': 0.06821, 'cD211': 0.05692}  # as inputs.py
HBARC_GEV_FM = 0.1973269804
# Categorical slots 1-5, validated (adjacent pairs; slots 1-3 also all pairs).  Contrast on white
# is below 3:1 for slots 2-5, so every series also has its own marker and a legend entry.
SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
MARKERS = ['s', 'o', 'D', '^', 'v']
METHOD = {'excited': (SLOTS[0], 's', 'excited-state fit (APAP)'),
          'plateau': (SLOTS[1], 'o', r'plateau, largest $t_s$'),
          'ext': (SLOTS[2], 'D', 'excited-state fit (APAP+APP)')}


def load(path):
    with open(path, 'rb') as dfile:
        return pickle.load(dfile)


def spectra(branch, ensemble, name):
    return load(CODE / 'mydata' / branch / 'spectra' / ensemble / name)


def mean_err(samples):
    return tp.cal_mean(samples), tp.cal_err(samples, 'bootstrap')


def a2_over_t0(ensemble):
    return (SPACING[ensemble] / inputs.SQRT_T0_FM) ** 2


def style():
    plt.rcParams.update({'font.size': 11})
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['text.usetex'] = True


def grid(rows, cols, size, sharex):
    style()
    fig, axes = plt.subplots(len(rows), len(cols), figsize=size, sharex=sharex, squeeze=False)
    for ax in axes.flat:
        ax.grid(color='#e0e0e0', linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
    return fig, axes


def points(ax, x, values, color, marker, label, offset, filled):
    mean = np.asarray([v[0] for v in values])
    err = np.asarray([v[1] for v in values])
    ax.errorbar(np.asarray(x, dtype=float) + offset, mean, err, fmt=marker, color=color, markersize=4,
                markerfacecolor=color if filled else 'white', elinewidth=1.2, capsize=2, linewidth=0, label=label)


def method(ax, x, values, name, offset):
    color, marker, label = METHOD[name]
    points(ax, x, values, color, marker, label, offset, filled=name != 'plateau')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, transparent=True, bbox_inches='tight')
    plt.close(fig)


def ratio_grid(size):
    fig, axes = grid(HADRONS, fx.MOMENTS[1:], size, True)
    for row, k in enumerate(HADRONS):
        for col, n in enumerate(fx.MOMENTS[1:]):
            axes[row, col].set_title(r'%s, $n=%d$' % (LABEL[k], n), fontsize=11)
        axes[row, 0].set_ylabel(r'$R_n$ (unmatched)')
    return fig, axes


def methods(tau):
    """R_n at one flow time against a^2/t0: plateau, excited-state fit, APAP+APP fit (pion)."""
    fig, axes = ratio_grid((12, 8.2))
    plateau = {e: spectra('main', e, 'results_three_largest_tsep_bootstrap.pckl') for e in STD}
    excited = {e: spectra('main', e, 'results_three_excited_bootstrap.pckl') for e in STD}
    ext = {e: spectra('ext', e, 'results_three_excited_bootstrap.pckl') for e in EXT}
    x = [a2_over_t0(e) for e in STD]
    for row, k in enumerate(HADRONS):
        for col, n in enumerate(fx.MOMENTS[1:]):
            ax = axes[row, col]
            method(ax, x, [mean_err(plateau[e][k][n][tau]) for e in STD], 'plateau', -0.007)
            method(ax, x, [mean_err(excited[e][k][n][tau]) for e in STD], 'excited', 0.0)
            shared = [e for e in EXT if k == 'pion' and tau in ext[e][k][n]]
            if shared:
                method(ax, [a2_over_t0(e) for e in shared], [mean_err(ext[e][k][n][tau]) for e in shared], 'ext', 0.007)
    for ax in axes[-1]:
        ax.set_xlabel(r'$a^2/t_0$')
        ax.set_xlim(0.12, 0.46)
    axes[0, 0].legend(fontsize=8, frameon=False)
    save(fig, 'methods_tf%d.pdf' % tau)


def flow(ensemble):
    """R_n against t/t0 >= 1 on one ensemble: plateau, excited-state fit, APAP+APP fit (pion)."""
    fig, axes = ratio_grid((12, 8.2))
    plateau = spectra('main', ensemble, 'results_three_largest_tsep_bootstrap.pckl')
    excited = spectra('main', ensemble, 'results_three_excited_bootstrap.pckl')
    has_ext = ensemble in EXT
    if has_ext:
        ext = spectra('ext', ensemble, 'results_three_excited_bootstrap.pckl')
        ext_details = spectra('ext', ensemble, 'details_three_excited_bootstrap.pckl')
    for row, k in enumerate(HADRONS):
        for col, n in enumerate(fx.MOMENTS[1:]):
            ax = axes[row, col]
            taus = [tau for tau in sorted(excited[k][n]) if tau >= 10]
            x = [tau / 10 for tau in taus]
            method(ax, x, [mean_err(plateau[k][n][tau]) for tau in taus], 'plateau', -0.02)
            method(ax, x, [mean_err(excited[k][n][tau]) for tau in taus], 'excited', 0.02)
            if k == 'pion' and has_ext:
                taus_ext = [tau for tau in sorted(ext[k][n]) if ext_details[k][n][tau]['dof'] >= fx.EXT_MIN_DOF]
                method(ax, [tau / 10 for tau in taus_ext], [mean_err(ext[k][n][tau]) for tau in taus_ext], 'ext', 0.0)
    for ax in axes[-1]:
        ax.set_xlabel(r'$t/t_0$')
    axes[0, 0].legend(fontsize=8, frameon=False)
    save(fig, 'methods_flow_%s.pdf' % ensemble)


def gaps(ensemble):
    """Fitted Delta_1 (top) and Delta_2 (bottom) [GeV] against t/t0 >= 1, standard branch (filled),
    and for the pion the APAP+APP fit beyond the last standard flow time (open)."""
    rows = [('Delta1', r'$\Delta_1$ [GeV]', fx.DELTA1_MIN_GEV), ('Delta2', r'$\Delta_2$ [GeV]', fx.DELTA2_MIN_GEV)]
    fig, axes = grid(rows, HADRONS, (12, 6.8), True)
    details = spectra('main', ensemble, 'details_three_excited_bootstrap.pckl')
    has_ext = ensemble in EXT
    if has_ext:
        ext = spectra('ext', ensemble, 'details_three_excited_bootstrap.pckl')
    gev = HBARC_GEV_FM / SPACING[ensemble]
    for col, k in enumerate(HADRONS):
        for i, n in enumerate(fx.MOMENTS):
            taus = [tau for tau in sorted(details[k][n]) if tau >= 10]
            series = [(taus, [details[k][n][tau] for tau in taus], True, r'$n=%d$' % n)]
            if k == 'pion' and has_ext:
                taus_ext = [tau for tau in sorted(ext[k][n]) if tau > taus[-1] and ext[k][n][tau]['dof'] >= fx.EXT_MIN_DOF]
                series.append((taus_ext, [ext[k][n][tau] for tau in taus_ext], False, None))
            for taus_s, fits, filled, legend in series:
                for row, (name, label, bound) in enumerate(rows):
                    values = [mean_err(fit['para'][:, fx.para_index(fit['cross'])[name]] * gev) for fit in fits]
                    points(axes[row, col], [tau / 10 + 0.015 * (i - 2) for tau in taus_s], values, SLOTS[i], MARKERS[i],
                           legend, 0.0, filled)
        for row, (name, label, bound) in enumerate(rows):
            axes[row, col].axhline(bound, color='#6b6b6b', linewidth=0.8, linestyle='--')
            axes[row, 0].set_ylabel(label)
        axes[0, col].set_title(r'%s, %s' % (LABEL[k], ensemble), fontsize=11)
        axes[-1, col].set_xlabel(r'$t/t_0$')
    axes[0, 0].legend(fontsize=8, frameon=False)
    save(fig, 'gaps_%s.pdf' % ensemble)


def cut(ensemble):
    """R_inf against the cut factor c (misc/excited_cut_scan.py)."""
    scan = load(CODE / 'mydata/main/cut_scan' / ('cut_scan_%s.pckl' % ensemble))
    taus = sorted(scan['pion'])
    fig, axes = ratio_grid((12, 8.2))
    for row, k in enumerate(HADRONS):
        for col, n in enumerate(fx.MOMENTS[1:]):
            ax = axes[row, col]
            for i, tau in enumerate(taus):
                factors = sorted(scan[k][tau])
                values = [mean_err(scan[k][tau][c][n]['R_inf']) for c in factors]
                points(ax, factors, values, SLOTS[i], MARKERS[i], r'$t/t_0=%.1f$' % (tau / 10), 0.02 * (i - 0.5), True)
            ax.axvline(fx.FLOW_RADIUS_FACTOR, color='#6b6b6b', linewidth=0.8, linestyle='--')
    for ax in axes[-1]:
        ax.set_xlabel(r'$c$')
    axes[0, 0].legend(fontsize=8, frameon=False)
    save(fig, 'cut_scan_%s.pdf' % ensemble)


def cross(tau):
    """Paired APAP - (APAP+APP)/2 at the largest t_s, against n, absolute and relative to R_n."""
    fig, axes = grid([0], [0, 1], (9, 3.6), True)
    for i, ensemble in enumerate(['cB211', 'cC211']):
        saved = load(CODE / 'mydata/ext/cross_term' / ('cross_term_%s_tf%d.pckl' % (ensemble, tau)))
        windows = saved['windows']
        moments = sorted(windows)
        tsep = max(windows[moments[0]])
        diff = [windows[n][tsep]['APAP'] - windows[n][tsep]['half-sum'] for n in moments]
        label = r'%s, $t_s=%d$' % (ensemble, tsep)
        points(axes[0, 0], moments, [mean_err(d) for d in diff], SLOTS[i], MARKERS[i], label, 0.05 * (i - 0.5), True)
        relative = [d / windows[n][tsep]['half-sum'] for d, n in zip(diff, moments) if n < 6]
        points(axes[0, 1], [n for n in moments if n < 6], [mean_err(r) for r in relative], SLOTS[i], MARKERS[i], label, 0.05 * (i - 0.5), True)
    axes[0, 0].set_ylabel(r'$R_n^{\rm APAP}-R_n^{({\rm APAP+APP})/2}$')
    axes[0, 1].set_ylabel(r'$R_n^{\rm APAP}/R_n^{({\rm APAP+APP})/2}-1$')
    for ax in axes[0]:
        ax.axhline(0, color='#6b6b6b', linewidth=0.8)
        ax.set_xlabel(r'$n$')
        ax.set_xticks([3, 4, 5, 6])
    axes[0, 0].legend(fontsize=8, frameon=False)
    save(fig, 'cross_tf%d.pdf' % tau)


def outer(tau):
    """R_inf without and with the outer arc (misc/excited_outer_check.py, uncorrelated fits) against
    a^2/t0."""
    checks = {e: load(CODE / 'mydata/main/outside' / e / ('outer_check_%s_bootstrap.pckl' % e)) for e in STD}
    x = np.asarray([a2_over_t0(e) for e in STD])
    fig, axes = ratio_grid((12, 8.2))
    for row, k in enumerate(HADRONS):
        for col, n in enumerate(fx.MOMENTS[1:]):
            ax = axes[row, col]
            for i, (fit, label) in enumerate((('inside', 'between source and sink'), ('joint', 'with the outer arc'))):
                values = [mean_err(checks[e][k][tau][n][fit]['R_inf']) for e in STD]
                points(ax, x, values, SLOTS[i], MARKERS[i], label, 0.005 * (2 * i - 1), True)
        axes[row, 0].set_ylabel(r'$R_\infty$ (unmatched)')
    for ax in axes[-1]:
        ax.set_xlabel(r'$a^2/t_0$')
        ax.set_xlim(0.12, 0.46)
    axes[0, 0].legend(fontsize=8, frameon=False)
    save(fig, 'outer_tf%d.pdf' % tau)


def main():
    parser = argparse.ArgumentParser(description='Figures of the excited-state analysis.')
    parser.add_argument('figure', choices=['methods', 'flow', 'gaps', 'cut', 'cross', 'outer'])
    parser.add_argument('target', type=str, help='flow index (10 t/t0) or ensemble, see the docstring')
    args = parser.parse_args()
    if args.figure in ('flow', 'gaps', 'cut'):
        {'flow': flow, 'gaps': gaps, 'cut': cut}[args.figure](args.target)
    else:
        {'methods': methods, 'cross': cross, 'outer': outer}[args.figure](int(args.target))


if __name__ == '__main__':
    main()
