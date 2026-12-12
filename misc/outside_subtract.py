#!/opt/anaconda3/bin/python3
"""Pion X part on the outer arc from the APAP data alone, with the backward pion subtracted.

Note, Sec. "Operator outside the source-sink interval".  On the outer arc, with s = T - t_s and
tau' = tau - t_s, the APAP correlator of the standard branch is

    z(tau') = (-1)^n C3_n(tau) exp(E0 s)
            = M00 + Re M10 [exp(-Delta1 tau') + exp(-Delta1 (s - tau'))] + Re M20 [...]
              + exp(E0 (T - 2 t_s)) y_X(tau').

The first line is the backward pion, the source-sink fit function (fit_three_excited.model without
the cross term) at separation s, taken with the parameters of the excited-state fit between source
and sink.  outside_app.py checks it with the APAP/APP split on cA211a, cB211 and cC211.  The remainder

    y_X(tau') = [z(tau') - backward(tau')] exp(-E0 (T - 2 t_s))

is the X part with the normalization of outside_app.py, (-1)^n (APAP + APP)/2 exp(E0 t_s).
Printed and saved for every ensemble, moment and t_s, with tau' >= tau_cut:

    P(tau') = y_X(tau') / (M00 [exp(-2 E0 tau') + exp(-2 E0 (s - tau'))]),

constant if X is one state at 2 E0, and its value at tau' = 1.2 and 1.4 fm (linear interpolation; the
outer arc of cA211 at t_s = 32 ends at 1.45 fm).  A free two-state fit of y_X does not determine the amplitudes: the two energies merge and the
amplitudes cancel.  The same quantities are computed from the APAP/APP split of outside_app.py where
it exists (extended branch, M00 of the extended-branch fit).  The figure shows P and the effective
energy of y_X at the smallest t_s against tau' in fm, and P(1.2 fm) against a^2.

    python3 outside_subtract.py -e cA211,cB211,cC211,cD211 -i 25 -x 26/33,25/33,25/33,none

-i is the standard-branch flow index, -x the extended-branch flow indices of the split for each
ensemble, separated by '/' ('none' where there is no split).  Requires analysis/main.py and
outside_region.py -r direct on the standard branch, and outside_app.py on the extended branch.
Run from code/misc; the modules of code/analysis are imported from ../analysis.
"""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.append('../analysis')
import funcs as tp
import inputs
import fit_three_excited as fx
from fit_three_excited import tau_cut


HBARC_GEV_FM = 0.1973269804
MOMENTS = (2, 3, 4, 5, 6)
TAU_FM = (1.2, 1.4)


def ensemble_params(ensemble, flow):
    class Args: pass
    Args.ensemble = ensemble
    Args.tech = 'bootstrap'
    Args.read2 = 'fast'
    Args.read3 = 'fast'
    Args.flow = flow
    return inputs.cal_params(Args)


def load_branch(params):
    """E0[resample] of the pion and the excited-state fits details['pion'][moment][flow index]."""
    spectra = Path('../%s/spectra/%s' % (params['datadir']['mydata'], params['ensemble']))
    two = tp.fast_read(spectra / ('results_two_%s_bootstrap.pckl' % params['ensemble']))
    details = tp.fast_read(spectra / 'details_three_excited_bootstrap.pckl')
    relen = details['pion'][2][sorted(details['pion'][2])[0]]['para'].shape[0]
    E0 = np.asarray([two[4]['pion'][ls][1] for ls in range(relen)])
    return E0, details['pion']


def subtracted(params, C3, E0, fit, moment, tsep, cut):
    """tau', s and y_X[resample, tau'] on the outer arc of one t_s from APAP minus the backward pion."""
    T = params['T']
    s = T - tsep
    tau = np.arange(cut, s // 2 + 1)
    z = (-1) ** moment * (C3[:, tsep + tau] + C3[:, T - tau]) / 2 * np.exp(E0[:, None] * s)
    index = fx.para_index(fit['cross'])
    columns = [index[name] for name in ('M00', 'M10', 'M20', 'Delta1', 'Delta2')]
    backward = np.asarray([fx.model(tau.astype(float), float(s), T, E0[ls], fit['para'][ls, columns], False)
                           for ls in range(len(E0))])
    return tau, s, (z - backward) * np.exp(-E0[:, None] * (T - 2 * tsep))


def two_pion_ratio(tau, s, u, E0):
    """P(tau') = u / [exp(-2 E0 tau') + exp(-2 E0 (s - tau'))] per resample."""
    return u / (np.exp(-2 * E0[:, None] * tau) + np.exp(-2 * E0[:, None] * (s - tau)))


def at_distance(tau, P, spacing, distance):
    """P[resample] at tau' = distance (fm), linear interpolation between the neighbouring points."""
    x = distance / spacing
    i = int(np.searchsorted(tau, x)) - 1
    assert 0 <= i < len(tau) - 1, (distance, tau[0] * spacing, tau[-1] * spacing)
    weight = (x - tau[i]) / (tau[i + 1] - tau[i])
    return (1 - weight) * P[:, i] + weight * P[:, i + 1]


def fmt(x):
    return '%.3f(%.3f)' % (tp.cal_mean(x), tp.cal_err(x, 'bootstrap'))


def analyse(points, M00, E0, spacing):
    """points[tsep] = (tau', s, y_X[resample, tau']).  u = y_X / M00, P(tau') and P at TAU_FM per t_s."""
    out = {'P': {}, 'u': {}, 'P_at': {}}
    for tsep, (tau, s, y) in points.items():
        u = y / M00[:, None]
        out['u'][tsep] = (tau, s, u)
        out['P'][tsep] = (tau, s, two_pion_ratio(tau, s, u, E0))
        out['P_at'][tsep] = {distance: at_distance(tau, out['P'][tsep][2], spacing, distance) for distance in TAU_FM}
    out['line'] = '  '.join('t_s=%d: %s' % (tsep, ' '.join('%s' % fmt(out['P_at'][tsep][distance]) for distance in TAU_FM))
                            for tsep in points)
    return out


def run_ensemble(ensemble, flow_std, flow_ext):
    params = ensemble_params(ensemble, 'std')
    gev = HBARC_GEV_FM / params['spacing']
    E0, details = load_branch(params)
    saved = tp.fast_read(Path('../%s/outside/%s/outside_%s.pckl' % (params['datadir']['mydata'], ensemble, ensemble)))
    assert saved['T'] == params['T'] and saved['tsep_list'] == params['tsep_list']
    cut = tau_cut(flow_std / 10, params['t0_over_a2'])
    print('%s pion: aE0 = %s, 2E0 = %.3f GeV, a = %.4f fm, L = %.2f fm; P at tau\' = %s fm' % (
        ensemble, fmt(E0), 2 * E0[0] * gev, params['spacing'], params['L'] * params['spacing'], ', '.join('%.1f' % d for d in TAU_FM)), flush=True)
    result = {'spacing': params['spacing'], 'T': params['T'], 'L': params['L'], 'E0': E0, 'flow_std': flow_std,
              'sub': {}, 'split': {}, 'E0_ext': None}
    for moment in MOMENTS:
        fit = details[moment][flow_std]
        assert fit['cross'] and not fit['outer'], (ensemble, moment)
        points = {tsep: subtracted(params, saved['C3']['pion'][moment][tsep][flow_std], E0, fit, moment, tsep, cut)
                  for tsep in params['tsep_list']}
        result['sub'][moment] = analyse(points, fit['para'][:, 0], E0, params['spacing'])
        print('  n=%d subtraction, t/t0=%.1f, tau_cut=%d  %s' % (moment, flow_std / 10, cut, result['sub'][moment]['line']), flush=True)
    if not flow_ext:
        return result
    params_ext = ensemble_params(ensemble, 'ext')
    E0_ext, details_ext = load_branch(params_ext)
    app = tp.fast_read(Path('../%s/outside/%s/outside_app_%s.pckl' % (params_ext['datadir']['mydata'], ensemble, ensemble)))
    result['E0_ext'] = E0_ext
    for flow in flow_ext:
        assert flow in app['taus'], (flow, app['taus'])
        result['split'][flow] = {}
        for moment in MOMENTS:
            fit = details_ext[moment][flow]
            assert not fit['cross'] and not fit['outer']
            points = {tsep: app['results'][flow][moment][tsep]['cross_points']['outside'] for tsep in params_ext['tsep_list']}
            points = {tsep: (tau, int(s[0]), y) for tsep, (tau, s, y) in points.items()}
            result['split'][flow][moment] = analyse(points, fit['para'][:, 0], E0_ext, params['spacing'])
            print('  n=%d split, t/t0=%.1f  %s' % (moment, flow / 10, result['split'][flow][moment]['line']), flush=True)
    return result


def plot(results, moment, path):
    """P(tau') and E_eff of y_X at the smallest t_s against tau' in fm, and P(1.2 fm) against a^2."""
    colors = {'cA211': 'tab:blue', 'cB211': 'tab:orange', 'cC211': 'tab:green', 'cD211': 'tab:red'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    lowest = 0.0
    for ensemble, result in results.items():
        a = result['spacing']
        gev = HBARC_GEV_FM / a
        color = colors[ensemble]
        entries = [('APAP$-$backward', result['flow_std'], result['sub'][moment], result['E0'], 'o', color)]
        entries += [('(APAP+APP)/2', flow, result['split'][flow][moment], result['E0_ext'], 's' if i == 0 else 'D', 'none')
                    for i, flow in enumerate(sorted(result['split']))]
        for i, (method, flow, entry, E0, marker, mfc) in enumerate(entries):
            tsep = min(entry['P'])
            label = '%s, %s, $t/t_0=%.1f$' % (ensemble, method, flow / 10)
            if i < 2:
                tau, s, P = entry['P'][tsep]
                axes[0].errorbar(tau * a + 0.01 * i, tp.cal_mean(P), tp.cal_err(P, 'bootstrap'), fmt=marker, ms=3, color=color, mfc=mfc,
                                 label=label)
                tau_u, s_u, u = entry['u'][tsep]
                ratio = (u[:, :-2] + u[:, 2:]) / (2 * u[:, 1:-1])
                with np.errstate(invalid='ignore'):
                    energy = np.arccosh(ratio) * gev
                axes[1].errorbar(tau_u[1:-1] * a + 0.01 * i, energy[0], np.nanstd(energy[1:], axis=0), fmt=marker, ms=3, color=color, mfc=mfc)
            value = entry['P_at'][tsep][1.2]
            lowest = min(lowest, tp.cal_mean(value) - tp.cal_err(value, 'bootstrap'))
            axes[2].errorbar(a ** 2 + 0.00008 * i, tp.cal_mean(value), tp.cal_err(value, 'bootstrap'), fmt=marker, ms=5, color=color, mfc=mfc)
        axes[1].axhline(2 * result['E0'][0] * gev, color=color, lw=0.6, ls=':')
    # Pure a^2 dependence through the coarsest standard-branch point, for comparison.
    coarsest = max(results, key=lambda ensemble: results[ensemble]['spacing'])
    a_max = results[coarsest]['spacing']
    anchor = tp.cal_mean(results[coarsest]['sub'][moment]['P_at'][min(results[coarsest]['sub'][moment]['P'])][1.2])
    grid = np.linspace(0, 0.009, 50)
    axes[2].plot(grid, anchor * grid / a_max ** 2, color='gray', lw=0.8, ls='--', label=r'$\propto a^2$ through %s' % coarsest)
    for marker, mfc, text in (('o', 'k', 'APAP$-$backward, $t/t_0=2.5$'), ('s', 'none', '(APAP+APP)/2, $t/t_0=2.5$ (cA211: 2.6)'),
                              ('D', 'none', '(APAP+APP)/2, $t/t_0=3.3$')):
        axes[2].errorbar([], [], [], fmt=marker, ms=5, color='k', mfc=mfc, label=text)
    axes[0].set_xlabel(r"$\tau'$ [fm]")
    axes[0].set_ylabel(r"$P(\tau')$")
    axes[0].legend(fontsize=7)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_xlabel(r"$\tau'$ [fm]")
    axes[1].set_ylabel(r'$E_{\rm eff}$ of $y_X$ [GeV]')
    axes[2].set_xlim(0, 0.009)
    axes[2].set_ylim(1.1 * lowest, -0.05 * lowest)
    axes[2].set_xlabel(r'$a^2$ [fm$^2$]')
    axes[2].set_ylabel(r"$P(\tau'=1.2\ {\rm fm})$")
    axes[2].legend(fontsize=7)
    fig.suptitle(r"Pion $X$ part on the outer arc, $n=%d$, smallest $t_s$; "
                 r"$P(\tau')=y_X/\{M_{00}[e^{-2E_0\tau'}+e^{-2E_0(s-\tau')}]\}$" % moment)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)
    print('Wrote %s' % path)


def main():
    parser = argparse.ArgumentParser(description='Pion X part on the outer arc, APAP minus the backward pion.')
    parser.add_argument('-e', '--ensembles', type=str, required=True, metavar='', help='ETMC ensembles, comma separated')
    parser.add_argument('-i', '--index', type=int, required=True, metavar='', help='standard-branch flow index (t/t0 = index/10)')
    parser.add_argument('-x', '--ext', type=str, required=True, metavar='',
                        help="extended-branch flow indices of the APAP/APP split per ensemble, '/' separated, or 'none'")
    args = parser.parse_args()
    ensembles = args.ensembles.split(',')
    ext = args.ext.split(',')
    assert len(ext) == len(ensembles), (ensembles, ext)

    results = {}
    for ensemble, flows in zip(ensembles, ext):
        results[ensemble] = run_ensemble(ensemble, args.index, [] if flows == 'none' else [int(flow) for flow in flows.split('/')])

    tp.write_data(Path('../mydata/main/outside/outside_subtract_tf%d.pckl' % args.index), results)
    for moment in (2, 4):
        plot(results, moment, Path('../figures/main/outside/outside_subtract_n%d_tf%d.pdf' % (moment, args.index)))


if __name__ == '__main__':
    main()
