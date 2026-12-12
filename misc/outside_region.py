#!/opt/anaconda3/bin/python3
"""Three-point function with the flowed operator outside the source-sink interval.

Note, Sec. "Operator outside the source-sink interval".  The standard C3 files store the
operator at all T times; the main analysis reads 0..t_s.  For t_s < tau < T the leading terms
are the backward hadron, which carries the operator on the outer arc, and X next to the sink
or the source while h_0 runs between them:

    C3(tau) = (-1)^n M_00 exp(-E_0 (T - t_s))
              + exp(-E_0 t_s) Re Y [exp(-E_X (tau - t_s)) + exp(-E_X (T - tau))] + ...

This script reads the full circle at the given flow indices for the standard branch and
resamples it exactly like the main analysis (same configurations, sources and bootstrap
list), and writes

    C3[hadron][moment][tsep][flow index] -> [resample, T]   (real part, as in the main analysis)

to ../mydata/main/outside/<ensemble>/outside_<ensemble>.pckl.

-f 1    fits B + A [exp(-E_X (tau - t_s)) + exp(-E_X (T - tau))] to the outer region and prints
        E_X, y = A / C3(t_s/2), and B relative to the prediction (-1)^n exp(-E_0 (T - 2 t_s)) C3(t_s/2);
        it also fits the outer ratio (-1)^n C3_n / [C3_2 (-E_0)^(n-2)] to a constant where the X term
        of C3_2 is below 1% (clean_window) and compares it with the inside excited-state R_inf.
-p      draws the outer profile and the outer ratio at the given flow index ('none': no plot).

    python3 outside_region.py -e cB211 -i 17,20,25 -r direct -f 0 -p none
    python3 outside_region.py -e cB211 -i 17,20,25 -r fast -f 1 -p 25
Run from code/misc; the modules of code/analysis are imported from ../analysis.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import os

import h5py as h5
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

import sys
sys.path.append('../analysis')
import funcs as tp
import inputs
import preprocess_etmc
import reading_etmc
from fit_three_excited import tau_cut


HBARC_GEV_FM = 0.1973269804


def read_full(job):
    """Source-averaged C3 over the full circle: {tsep: {moment: [flow, T]}}."""
    record, taus = job
    dt_list = record['dt_list']
    with h5.File(record['c3']['APAP'], 'r') as three_file:
        assert [int(value) for value in three_file.attrs['tau_list']] == reading_etmc.STD_TAUS, record
        # Same source rule as reading_etmc.read_record_std: sources shared by all tsep.
        sources = set(three_file['O4/dt%d' % dt_list[0]].keys())
        for dt in dt_list[1:]:
            sources &= set(three_file['O4/dt%d' % dt].keys())
        sources = sorted(sources)
        c3 = {}
        for dt in dt_list:
            c3[dt] = {}
            for moment, operator in reading_etmc.OPERATORS.items():
                values = 0
                for source in sources:
                    group = three_file['%s/dt%d/%s' % (operator, dt, source)]
                    values = values + np.asarray([group['tau%02d' % tau][:] for tau in taus], dtype=float)
                c3[dt][moment] = values / len(sources)
    return c3


def read_ensemble(params, taus):
    """Full-circle C3 per configuration, in the configuration order of the main cache."""
    _, _, metadata_file = reading_etmc.cache_files(params)
    metadata = tp.fast_read(metadata_file)
    data3 = {}
    for hadron in params['key_3pt']:
        records = reading_etmc.discover_std(params['ensemble'], hadron, params['tsep_list'])
        assert [(record['sub'], record['conf']) for record in records] == metadata['confs'][hadron], hadron
        print('Reading %s %s: %d configurations, full circle' % (params['ensemble'], hadron, len(records)), flush=True)
        with Pool(processes=os.cpu_count()) as pool:
            results = pool.map(read_full, [(record, taus) for record in records], chunksize=4)
        data3[hadron] = {moment: {dt: np.asarray([result[dt][moment] for result in results]) for dt in params['tsep_list']}
                         for moment in reading_etmc.MOMENTS}
    return data3


def resample(params, data3, taus):
    relists = preprocess_etmc.resample_lists(params)
    out = {}
    for hadron in data3:
        out[hadron] = {}
        for moment in data3[hadron]:
            out[hadron][moment] = {}
            for dt in data3[hadron][moment]:
                samples = preprocess_etmc.resample_c3(params, relists[hadron], data3[hadron][moment][dt])
                out[hadron][moment][dt] = {tau: samples[:, itau, :] for itau, tau in enumerate(taus)}
    return out


def outer_basis(tau, tsep, T, energy):
    """Columns: backward hadron (constant) and the X term near sink and source."""
    return np.stack([np.ones_like(tau, dtype=float), np.exp(-energy * (tau - tsep)) + np.exp(-energy * (T - tau))], axis=1)


def fit_outer(C, tsep, T, cut):
    """C(tau) = B + A [exp(-E_X (tau - tsep)) + exp(-E_X (T - tau))] on tsep + cut <= tau <= T - cut.

    Diagonal errors; B and A by linear least squares at fixed E_X (variable projection).
    Returns [B, A, E_X] per sample, chi2 and dof of the central sample.
    """
    tau = np.arange(tsep + cut, T - cut + 1)
    y = C[:, tau]
    sigma = tp.cal_err(y, 'bootstrap')

    def linear(energy, yy):
        basis = outer_basis(tau, tsep, T, energy) / sigma[:, None]
        coef, *_ = np.linalg.lstsq(basis, yy / sigma, rcond=None)
        return coef, basis @ coef - yy / sigma

    def chi2(energy, yy):
        return float(np.sum(linear(energy, yy)[1] ** 2))

    grid = np.linspace(0.02, 1.5, 149)
    para = []
    for ls in range(len(C)):
        values = [chi2(energy, y[ls]) for energy in grid]
        i = int(np.argmin(values))
        res = minimize_scalar(lambda e: chi2(e, y[ls]), bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method='bounded')
        coef, _ = linear(res.x, y[ls])
        para.append([coef[0], coef[1], res.x])
        if ls == 0:
            chi2_central = res.fun
    return np.asarray(para), chi2_central, len(tau) - 3


def fit_all(params, C3, taus):
    """fits[hadron][moment][tsep][flow index] -> dict(para, chi2, dof, cut)."""
    T = params['T']
    fits = {}
    for hadron in C3:
        fits[hadron] = {}
        for moment in C3[hadron]:
            fits[hadron][moment] = {}
            for tsep in params['tsep_list']:
                fits[hadron][moment][tsep] = {}
                for tau_flow in taus:
                    cut = tau_cut(tau_flow / 10, params['t0_over_a2'])
                    para, chi2, dof = fit_outer(C3[hadron][moment][tsep][tau_flow], tsep, T, cut)
                    fits[hadron][moment][tsep][tau_flow] = {'para': para, 'chi2': chi2, 'dof': dof, 'cut': cut}
    return fits


def outer_ratio(C3h, moment, tsep, tau_flow, E0):
    """(-1)^n C3_n / [C3_2 (-E_0)^(n-2)] over the full circle: R_n^inf for the backward hadron."""
    return (-1) ** moment * C3h[moment][tsep][tau_flow] / (C3h[2][tsep][tau_flow] * (-E0[:, None]) ** (moment - 2))


def clean_window(tsep, T, E0):
    """Outer points where the X term of C3_2 is below 1% of the backward hadron, assuming E_X >= 2 E_0:
    exp(E_0 (T - 2 t_s) - 2 E_0 u) < 0.01 for u = tau - t_s and for T - tau.  May be empty."""
    u_min = int(np.ceil((T - 2 * tsep) / 2 + np.log(100) / (2 * E0)))
    return np.arange(tsep + u_min, T - u_min + 1)


def constant_fit(y):
    """Weighted mean per sample with the bootstrap errors of the points; chi2 of the central sample."""
    sigma = tp.cal_err(y, 'bootstrap')
    weight = 1 / sigma ** 2
    value = (y * weight).sum(axis=1) / weight.sum()
    chi2 = float(np.sum(((y[0] - value[0]) / sigma) ** 2))
    return value, chi2, y.shape[1] - 1


def load_E0(params, hadron):
    spectra = Path('../%s/spectra/%s' % (params['datadir']['mydata'], params['ensemble']))
    two = tp.fast_read(spectra / ('results_two_%s_bootstrap.pckl' % params['ensemble']))
    return np.asarray([two[4][hadron][ls][1] for ls in range(params['relen'])])


def load_inside(params):
    spectra = Path('../%s/spectra/%s' % (params['datadir']['mydata'], params['ensemble']))
    return tp.fast_read(spectra / 'details_three_excited_bootstrap.pckl')


def fmt(x):
    return '%.4f(%.4f)' % (tp.cal_mean(x), tp.cal_err(x, 'bootstrap'))


def report(params, C3, fits, taus):
    """E_X; backward plateau relative to (-1)^n exp(-E0 (T - 2 ts)) times the inside midpoint;
    R_n from the backward plateau compared with the inside excited-state fit."""
    T = params['T']
    gev = HBARC_GEV_FM / params['spacing']
    details = load_inside(params)
    for hadron in C3:
        E0 = load_E0(params, hadron)
        print('%s %s: E0 = %s (2 E0 = %.3f GeV)' % (params['ensemble'], hadron, fmt(E0), 2 * tp.cal_mean(E0) * gev))
        for tau_flow in taus:
            for moment in sorted(C3[hadron]):
                parts = []
                for tsep in params['tsep_list']:
                    fit = fits[hadron][moment][tsep][tau_flow]
                    B, A, EX = fit['para'].T
                    mid = C3[hadron][moment][tsep][tau_flow][:, tsep // 2]
                    plateau = (-1) ** moment * B / mid / np.exp(-E0 * (T - 2 * tsep))
                    parts.append('ts=%d E_X=%s GeV y=%s back/exp=%s chi2=%.1f/%d' % (
                        tsep, fmt(EX * gev), fmt(A / mid), fmt(plateau), fit['chi2'], fit['dof']))
                print('  t/t0=%.1f n=%d cut=%d  %s' % (tau_flow / 10, moment, fits[hadron][moment][params['tsep_list'][0]][tau_flow]['cut'], ' | '.join(parts)), flush=True)
            for moment in range(3, 7):
                inside = details[hadron][moment][tau_flow]['R_inf']
                parts = []
                for tsep in params['tsep_list']:
                    window = clean_window(tsep, T, tp.cal_mean(E0))
                    if len(window) == 0:
                        parts.append('ts=%d (T-ts=%d) no clean window' % (tsep, T - tsep))
                        continue
                    value, chi2, dof = constant_fit(outer_ratio(C3[hadron], moment, tsep, tau_flow, E0)[:, window])
                    parts.append('ts=%d (T-ts=%d) R_out=%s chi2=%.1f/%d [%d..%d]' % (tsep, T - tsep, fmt(value), chi2, dof, window[0], window[-1]))
                print('  t/t0=%.1f R n=%d inside(excited)=%s  %s' % (tau_flow / 10, moment, fmt(inside), ' | '.join(parts)), flush=True)


def plot_profile(params, C3, hadron, tau_flow, figure_dir):
    """(-1)^n C3_n(tau) exp(E_0 (T - 2 t_s)) / C3_n(t_s/2) on the outer arc, sink side; 1 = backward hadron."""
    T = params['T']
    E0 = load_E0(params, hadron)
    cut = tau_cut(tau_flow / 10, params['t0_over_a2'])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for moment, ax in zip(range(1, 7), axes.flat):
        for itsep, tsep in enumerate(params['tsep_list']):
            color = inputs.clrscm(len(params['tsep_list']), itsep)
            C = C3[hadron][moment][tsep][tau_flow]
            tau = np.arange(tsep, (T + tsep) // 2 + 1)
            Q = (-1) ** moment * C[:, tau] * np.exp(E0[:, None] * (T - 2 * tsep)) / C[:, tsep // 2][:, None]
            ax.errorbar(tau - tsep + 0.15 * itsep, tp.cal_mean(Q), yerr=tp.cal_err(Q, params['tech']), ls='None', marker='o', ms=3,
                        color=color, mec=color, capsize=1.5, fillstyle='none', label=r'$t_s=%d$' % tsep)
        ax.axvspan(0, cut, facecolor='k', alpha=0.08, edgecolor='none')
        ax.axhline(1, color='k', lw=0.8, ls='--')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_ylim([-2, 4])
        ax.set_title(r'$n=%d$' % moment, fontsize=16)
        if moment > 3:
            ax.set_xlabel(r'$\tau-t_s$')
    axes[0, 0].legend(fontsize=11, frameon=False)
    fig.suptitle(r'%s \quad $%s$ \quad $t/t_0=%.1f$: \ $(-1)^n C^3_n(\tau)\,e^{E_0(T-2t_s)}/C^3_n(t_s/2)$' % (params['ensemble'], inputs.labels(hadron), tau_flow / 10), fontsize=15)
    plt.tight_layout()
    plt.savefig(figure_dir / ('outside_profile_%s_tf%d.pdf' % (hadron, tau_flow)))
    plt.close()


def plot_ratio(params, C3, hadron, tau_flow, figure_dir):
    """Outer ratio on the sink half of the outer arc with its constant fit and the inside R_inf."""
    T = params['T']
    E0 = load_E0(params, hadron)
    details = load_inside(params)
    cut = tau_cut(tau_flow / 10, params['t0_over_a2'])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for moment, ax in zip(range(3, 7), axes.flat):
        inside = details[hadron][moment][tau_flow]['R_inf']
        mean, err = tp.cal_mean(inside), tp.cal_err(inside, params['tech'])
        ax.axhspan(mean - err, mean + err, facecolor='k', alpha=0.15, edgecolor='none', label=r'inside, excited fit')
        scale = err
        for itsep, tsep in enumerate(params['tsep_list']):
            color = inputs.clrscm(len(params['tsep_list']), itsep)
            ratio = outer_ratio(C3[hadron], moment, tsep, tau_flow, E0)
            tau = np.arange(tsep + cut, (T + tsep) // 2 + 1)
            ax.errorbar(tau - tsep + 0.15 * itsep, tp.cal_mean(ratio[:, tau]), yerr=tp.cal_err(ratio[:, tau], params['tech']), ls='None',
                        marker='o', ms=3, color=color, mec=color, capsize=1.5, fillstyle='none', label=r'$t_s=%d$' % tsep)
            window = clean_window(tsep, T, tp.cal_mean(E0))
            if len(window) == 0:
                continue
            value, _, _ = constant_fit(ratio[:, window])
            vm, ve = tp.cal_mean(value), tp.cal_err(value, params['tech'])
            ax.fill_between([window[0] - tsep, (T - tsep) / 2], vm - ve, vm + ve, facecolor=color, alpha=0.3, edgecolor='none')
            scale = max(scale, ve)
        ax.set_ylim([mean - 10 * scale, mean + 10 * scale])
        ax.set_title(r'$n=%d$' % moment, fontsize=16)
        if moment > 4:
            ax.set_xlabel(r'$\tau-t_s$')
    axes[0, 0].legend(fontsize=10, frameon=False, ncol=2)
    fig.suptitle(r'%s \quad $%s$ \quad $t/t_0=%.1f$: \ $(-1)^n C^3_n/[C^3_2(-E_0)^{n-2}]$ on the outer arc' % (params['ensemble'], inputs.labels(hadron), tau_flow / 10), fontsize=15)
    plt.tight_layout()
    plt.savefig(figure_dir / ('outside_ratio_%s_tf%d.pdf' % (hadron, tau_flow)))
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='C3 with the operator outside the source-sink interval.')
    parser.add_argument('-e', '--ensemble', type=str, required=True, metavar='', help='ETMC ensemble')
    parser.add_argument('-i', '--indices', type=str, required=True, metavar='', help='flow indices, comma separated (t/t0 = index/10)')
    parser.add_argument('-r', '--read', type=str, required=True, choices=['direct', 'fast'], help='read the raw files or the cache of this script')
    parser.add_argument('-f', '--fit', type=int, required=True, choices=[0, 1], help='1: fit the outer region and print E_X, y and R_out')
    parser.add_argument('-p', '--plot', type=str, required=True, metavar='', help="flow index to plot, or 'none'")
    args = parser.parse_args()

    class Args: pass
    Args.ensemble = args.ensemble
    Args.tech = 'bootstrap'
    Args.read2 = 'fast'
    Args.read3 = 'fast'
    Args.flow = 'std'
    params = inputs.cal_params(Args)
    taus = [int(value) for value in args.indices.split(',')]

    out_dir = Path('../%s/outside/%s' % (params['datadir']['mydata'], params['ensemble']))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / ('outside_%s.pckl' % params['ensemble'])
    if args.read == 'direct':
        C3 = resample(params, read_ensemble(params, taus), taus)
        tp.write_data(out_file, {'taus': taus, 'T': params['T'], 'tsep_list': params['tsep_list'], 'C3': C3})
    else:
        saved = tp.fast_read(out_file)
        assert saved['taus'] == taus, (saved['taus'], taus)
        C3 = saved['C3']
    params['relen'] = params['boots_num'] + 1
    if args.fit == 1:
        fits = fit_all(params, C3, taus)
        tp.write_data(out_dir / ('outside_fits_%s.pckl' % params['ensemble']), fits)
        report(params, C3, fits, taus)
    if args.plot != 'none':
        plot_index = int(args.plot)
        assert plot_index in taus, (plot_index, taus)
        figure_dir = Path('../%s/outside/%s' % (params['figures'], params['ensemble']))
        figure_dir.mkdir(parents=True, exist_ok=True)
        for hadron in C3:
            plot_profile(params, C3, hadron, plot_index, figure_dir)
            plot_ratio(params, C3, hadron, plot_index, figure_dir)


if __name__ == '__main__':
    main()
