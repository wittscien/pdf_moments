#!/opt/anaconda3/bin/python3
"""Pion C3 on the full time circle, split with the two spectator boundary conditions (extended branch).

Note, Sec. "Operator outside the source-sink interval".  With the operator on the outer arc
(t_s < tau < T) the time boundary lies between the operator and the source.  In the backward
hadron terms (e, f) the hadron crosses it, so these terms change sign between APAP and APP; in the
X terms (g, h) that segment carries X or the vacuum and they keep their sign.  On the outer arc

    (APAP - APP)/2 = (-1)^n [M00 exp(-E0 (T - t_s)) + excited states]                       (e, f)
    (APAP + APP)/2 = (-1)^n exp(-E0 t_s) [X exp(-E_X (tau - t_s)) + X* exp(-E_X (T - tau))]   (g, h)

and between source and sink (APAP + APP)/2 holds (a, b) and (APAP - APP)/2 holds (c, d), with the
same X and E_X.  With s = T - t_s, tau' = tau - t_s on the outer arc and s = t_s, tau' = tau inside,
each arc symmetrized about its midpoint:

    backward  y_e(tau') = (-1)^n (APAP - APP)/2 exp(E0 s)                  -> M00
    cross     y_X(tau') = (-1)^n (APAP + APP)/2 exp(E0 t_s)        outer arc
              y_X(tau') = (APAP - APP)/2 exp(E0 (T - t_s))          inside
                        = Re X [exp(-E_X tau') + exp(-E_X (s - tau'))]

Printed for every moment, t_s and flow index: y_e / M00 on the outer arc, with M00 from the
excited-state fit of the extended branch (APAP+APP between source and sink, no X), and fits of
y_X = A [exp(-E tau') + exp(-E (s - tau'))] inside, outside and to both with one A and E.  Only
tau' >= tau_cut is used.  The data are read and resampled like the extended branch of
analysis/main.py (same configurations, sources and bootstrap samples); between source and sink the
half-sum is checked to equal the main-analysis cache exactly.

    python3 outside_app.py -e cB211 -i 25,33,41 -p 25
    python3 outside_app.py -e cA211 -i 26,29,33 -p 26

Requires analysis/main.py on the extended branch of the ensemble: cB211 and cC211 (t/t0 = 2.5,
2.9, ..., 4.9, 5.0, one file per configuration and t_s) or cA211 (cA211a only, t/t0 = 2.6, ..., 5.0,
one file per configuration).
Run from code/misc; the modules of code/analysis are imported from ../analysis.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import os

import h5py as h5
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

import sys
sys.path.append('../analysis')
import funcs as tp
import inputs
import preprocess_etmc
import reading_etmc
import fit_three_excited as fx
from fit_three_excited import tau_cut


HBARC_GEV_FM = 0.1973269804
MOMENTS = (2, 3, 4, 5, 6)
BCS = ('APAP', 'APP')


def read_full(job):
    """{tsep: {bc: {moment: [flow, T]}}}, source-averaged like reading_etmc.half_sum."""
    record, taus, T = job
    if record['branch'] == 'ext_BC':
        # cB211, cC211: one file per configuration and tsep.
        paths = {dt: (record['c3'][dt]['APAP'], record['c3'][dt]['APP']) for dt in record['dt_list']}
        tau_attr = 'flow_tau_list'
    else:
        # cA211a: one file per configuration with all tsep.
        assert record['branch'] == 'ext_A', record['branch']
        paths = {dt: (record['c3']['APAP'], record['c3']['APP']) for dt in record['dt_list']}
        tau_attr = 'tau_list'
    out = {}
    for dt in record['dt_list']:
        with h5.File(paths[dt][0], 'r') as apap_file, h5.File(paths[dt][1], 'r') as app_file:
            stored = [int(value) for value in apap_file.attrs[tau_attr]]
            assert stored == [int(value) for value in app_file.attrs[tau_attr]], record
            assert all(tau in stored for tau in taus), (taus, stored)
            sources = sorted(set(apap_file['O4/dt%d' % dt].keys()) & set(app_file['O4/dt%d' % dt].keys()))
            out[dt] = {}
            for bc, three_file in zip(BCS, (apap_file, app_file)):
                out[dt][bc] = {}
                for moment, operator in reading_etmc.OPERATORS.items():
                    values = np.zeros((len(taus), T))
                    for source in sources:
                        group = three_file['%s/dt%d/%s' % (operator, dt, source)]
                        values += np.asarray([group['tau%02d' % tau][:] for tau in taus], dtype=float)
                    out[dt][bc][moment] = values / len(sources)
    return out


def read_ensemble(params, metadata, data3, taus):
    """raw[bc][moment][tsep] -> [configuration, flow, T] in the configuration order of the cache."""
    records = reading_etmc.discover_ext(params['ensemble'], params['tsep_list'])
    assert [(record['sub'], record['conf']) for record in records] == metadata['confs']['pion']
    print('Reading %s pion APAP and APP: %d configurations, full circle' % (params['ensemble'], len(records)), flush=True)
    with Pool(processes=os.cpu_count()) as pool:
        results = pool.map(read_full, [(record, taus, params['T']) for record in records], chunksize=4)
    raw = {bc: {moment: {dt: np.asarray([result[dt][bc][moment] for result in results]) for dt in params['tsep_list']}
                for moment in reading_etmc.MOMENTS} for bc in BCS}
    for moment in reading_etmc.MOMENTS:
        for dt in params['tsep_list']:
            for itau, tau in enumerate(taus):
                iflow = list(metadata['tau_list']).index(tau)
                half_sum = (raw['APAP'][moment][dt][:, itau, :dt + 1] + raw['APP'][moment][dt][:, itau, :dt + 1]) / 2
                assert np.array_equal(half_sum, data3['pion-PDF-n_%d' % moment][dt][:, iflow, :]), (moment, dt, tau)
    return raw


def resample(params, raw, taus):
    """C3[bc][moment][tsep][flow index] -> [resample, T]."""
    relist = preprocess_etmc.resample_lists(params)['pion']
    out = {}
    for bc in raw:
        out[bc] = {}
        for moment in MOMENTS:
            out[bc][moment] = {}
            for dt in params['tsep_list']:
                samples = preprocess_etmc.resample_c3(params, relist, raw[bc][moment][dt])
                out[bc][moment][dt] = {tau: samples[:, itau, :] for itau, tau in enumerate(taus)}
    return out


def outer_backward(C3, moment, tsep, tau_flow, T, E0, cut):
    """tau' and y_e(tau') on the outer arc, symmetrized, tau' = cut .. (T - tsep)/2."""
    half_diff = (C3['APAP'][moment][tsep][tau_flow] - C3['APP'][moment][tsep][tau_flow]) / 2
    s = T - tsep
    tau = np.arange(cut, s // 2 + 1)
    sym = (half_diff[:, tsep + tau] + half_diff[:, T - tau]) / 2
    return tau, (-1) ** moment * sym * np.exp(E0[:, None] * s)


def cross_points(C3, moment, tsep, tau_flow, T, E0, cut):
    """{'inside' | 'outside': (tau', s, y_X)} symmetrized on each arc."""
    apap = C3['APAP'][moment][tsep][tau_flow]
    app = C3['APP'][moment][tsep][tau_flow]
    tau_in = np.arange(cut, tsep // 2 + 1)
    half_diff = (apap - app) / 2
    y_in = (half_diff[:, tau_in] + half_diff[:, tsep - tau_in]) / 2 * np.exp(E0[:, None] * (T - tsep))
    s = T - tsep
    tau_out = np.arange(cut, s // 2 + 1)
    half_sum = (apap + app) / 2
    y_out = (-1) ** moment * (half_sum[:, tsep + tau_out] + half_sum[:, T - tau_out]) / 2 * np.exp(E0[:, None] * tsep)
    return {'inside': (tau_in, np.full(len(tau_in), tsep), y_in), 'outside': (tau_out, np.full(len(tau_out), s), y_out)}


def fit_cosh(tau, s, y):
    """y = A [exp(-E tau) + exp(-E (s - tau))]; diagonal errors, A by linear least squares at fixed E.
    Returns [A, E] per sample, chi2 and dof of the central sample."""
    sigma = tp.cal_err(y, 'bootstrap')

    def solve(energy, yy):
        column = (np.exp(-energy * tau) + np.exp(-energy * (s - tau))) / sigma
        amplitude = column @ (yy / sigma) / (column @ column)
        return amplitude, float(np.sum((amplitude * column - yy / sigma) ** 2))

    grid = np.linspace(0.005, 1.5, 300)
    para = []
    for ls in range(len(y)):
        values = [solve(energy, y[ls])[1] for energy in grid]
        i = int(np.argmin(values))
        res = minimize_scalar(lambda e: solve(e, y[ls])[1], bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method='bounded')
        para.append([solve(res.x, y[ls])[0], res.x])
        if ls == 0:
            chi2 = res.fun
    return np.asarray(para), chi2, len(tau) - 2


def effective_energy(tau, y):
    """E_eff(tau') = arccosh{[y(tau'-1) + y(tau'+1)] / [2 y(tau')]}, exact for one cosh about s/2."""
    ratio = (y[:, :-2] + y[:, 2:]) / (2 * y[:, 1:-1])
    with np.errstate(invalid='ignore'):
        return tau[1:-1], np.arccosh(ratio)


def fmt(x):
    return '%.4f(%.4f)' % (tp.cal_mean(x), tp.cal_err(x, 'bootstrap'))


def report(params, C3, taus, E0, M00):
    T = params['T']
    gev = HBARC_GEV_FM / params['spacing']
    print('%s pion: E0 = %s = %.3f GeV, 2 E0 = %.3f GeV' % (params['ensemble'], fmt(E0), tp.cal_mean(E0) * gev, 2 * tp.cal_mean(E0) * gev))
    results = {}
    for tau_flow in taus:
        cut = tau_cut(tau_flow / 10, params['t0_over_a2'])
        results[tau_flow] = {}
        for moment in MOMENTS:
            results[tau_flow][moment] = {}
            for tsep in params['tsep_list']:
                tau, y_e = outer_backward(C3, moment, tsep, tau_flow, T, E0, cut)
                ratio = y_e / M00[tau_flow][moment][:, None]
                picks = [0, len(tau) // 2, len(tau) - 1]
                backward = '  '.join('%d:%s' % (tau[i], fmt(ratio[:, i])) for i in picks)
                points = cross_points(C3, moment, tsep, tau_flow, T, E0, cut)
                fits = {}
                for label in ('inside', 'outside'):
                    fits[label] = fit_cosh(*points[label])
                joint = tuple(np.concatenate([points[label][i] for label in ('inside', 'outside')], axis=-1) for i in range(3))
                fits['joint'] = fit_cosh(*joint)
                cross = '  '.join('%s E=%.3f(%.3f) GeV A=%s [%.0f/%d]' % (
                    label, tp.cal_mean(fit[0][:, 1]) * gev, tp.cal_err(fit[0][:, 1], 'bootstrap') * gev, fmt(fit[0][:, 0]), fit[1], fit[2])
                    for label, fit in fits.items())
                print('t/t0=%.1f n=%d ts=%d cut=%d  y_e/M00 at tau\' %s' % (tau_flow / 10, moment, tsep, cut, backward), flush=True)
                print('    cross: %s' % cross, flush=True)
                results[tau_flow][moment][tsep] = {'tau_backward': tau, 'backward_ratio': ratio, 'cross_points': points, 'cross_fits': fits}
    return results


def plot(params, results, tau_flow, moment, E0, figure_dir):
    gev = HBARC_GEV_FM / params['spacing']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colors = ['tab:blue', 'tab:orange', 'tab:green']
    for color, tsep in zip(colors, params['tsep_list']):
        entry = results[tau_flow][moment][tsep]
        tau = entry['tau_backward']
        ratio = entry['backward_ratio']
        axes[0].errorbar(tau, tp.cal_mean(ratio), tp.cal_err(ratio, 'bootstrap'), fmt='o', ms=3, color=color, label='$t_s=%d$' % tsep)
        para = entry['cross_fits']['joint'][0]
        for label, marker in (('inside', 's'), ('outside', 'o')):
            tau_x, s_x, y_x = entry['cross_points'][label]
            axes[1].errorbar(tau_x + (0.15 if label == 'inside' else 0), tp.cal_mean(y_x), tp.cal_err(y_x, 'bootstrap'), fmt=marker, ms=3,
                             color=color, mfc='none' if label == 'inside' else color,
                             label='$t_s=%d$, %s' % (tsep, label))
            fine = np.linspace(tau_x[0], tau_x[-1], 100)
            curve = para[0, 0] * (np.exp(-para[0, 1] * fine) + np.exp(-para[0, 1] * (s_x[0] - fine)))
            axes[1].plot(fine, curve, color=color, lw=0.8, ls='--' if label == 'inside' else '-')
            tau_e, energy = effective_energy(tau_x, y_x)
            axes[2].errorbar(tau_e + (0.15 if label == 'inside' else 0), energy[0] * gev, np.nanstd(energy[1:], axis=0) * gev, fmt=marker, ms=3,
                             color=color, mfc='none' if label == 'inside' else color)
    axes[0].axhline(1, color='k', lw=0.8)
    axes[0].set_xlabel(r"$\tau'$ on the outer arc")
    axes[0].set_ylabel(r'$y_e/M_{00}$, from (APAP$-$APP)/2')
    axes[0].legend(fontsize=8)
    axes[1].set_yscale('log')
    axes[1].set_xlabel(r"$\tau'$")
    axes[1].set_ylabel(r'$y_X$')
    axes[1].legend(fontsize=7, ncol=2)
    axes[2].axhline(2 * tp.cal_mean(E0) * gev, color='k', lw=0.8, ls=':', label=r'$2E_0$')
    axes[2].axhline(0.85, color='k', lw=0.8, ls='--', label=r'$m_\pi+m_\eta$')
    axes[2].set_ylim(0, 1.5)
    axes[2].set_xlabel(r"$\tau'$")
    axes[2].set_ylabel(r'$E_{\rm eff}$ of $y_X$ [GeV]')
    axes[2].legend(fontsize=8)
    fig.suptitle('%s pion, $n=%d$, $t/t_0=%.1f$' % (params['ensemble'], moment, tau_flow / 10))
    plt.tight_layout()
    path = figure_dir / ('outside_app_%s_n%d_tf%d.pdf' % (params['ensemble'], moment, tau_flow))
    plt.savefig(path)
    plt.close(fig)
    print('Wrote %s' % path)


def main():
    parser = argparse.ArgumentParser(description='Pion C3 on the full circle, split with APAP and APP.')
    parser.add_argument('-e', '--ensemble', type=str, required=True, metavar='', help='ETMC ensemble with extended data (cA211, cB211 or cC211)')
    parser.add_argument('-i', '--indices', type=str, required=True, metavar='', help='flow indices, comma separated (t/t0 = index/10)')
    parser.add_argument('-p', '--plot', type=str, required=True, metavar='', help="flow index to plot, or 'none'")
    args = parser.parse_args()

    class Args: pass
    Args.ensemble = args.ensemble
    Args.tech = 'bootstrap'
    Args.read2 = 'fast'
    Args.read3 = 'fast'
    Args.flow = 'ext'
    params = inputs.cal_params(Args)
    assert params['key_3pt'] == ['pion'], params['key_3pt']
    taus = [int(value) for value in args.indices.split(',')]

    data2, data3, metadata = reading_etmc.reading(params, 'fast', 'fast')
    C3 = resample(params, read_ensemble(params, metadata, data3, taus), taus)
    params['relen'] = params['boots_num'] + 1

    spectra = Path('../%s/spectra/%s' % (params['datadir']['mydata'], params['ensemble']))
    two = tp.fast_read(spectra / ('results_two_%s_bootstrap.pckl' % params['ensemble']))
    E0 = np.asarray([two[4]['pion'][ls][1] for ls in range(params['relen'])])
    details = tp.fast_read(spectra / 'details_three_excited_bootstrap.pckl')
    M00 = {}
    for tau_flow in taus:
        M00[tau_flow] = {}
        for moment in MOMENTS:
            fit = details['pion'][moment][tau_flow]
            assert not fit['cross'] and not fit['outer']
            # M00 normalizes y_e, so its fit must be determined (t/t0 <= 3.3 on cA211 and cB211).
            assert fit['dof'] >= fx.EXT_MIN_DOF, (tau_flow, moment, fit['dof'])
            M00[tau_flow][moment] = fit['para'][:, 0]

    results = report(params, C3, taus, E0, M00)
    out_dir = Path('../%s/outside/%s' % (params['datadir']['mydata'], params['ensemble']))
    out_dir.mkdir(parents=True, exist_ok=True)
    tp.write_data(out_dir / ('outside_app_%s.pckl' % params['ensemble']), {'taus': taus, 'results': results})
    if args.plot != 'none':
        plot_index = int(args.plot)
        assert plot_index in taus, (plot_index, taus)
        figure_dir = Path('../%s/outside/%s' % (params['figures'], params['ensemble']))
        figure_dir.mkdir(parents=True, exist_ok=True)
        for moment in MOMENTS:
            plot(params, results, plot_index, moment, E0, figure_dir)


if __name__ == '__main__':
    main()
