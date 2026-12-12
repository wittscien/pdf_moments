#!/opt/anaconda3/bin/python3
"""Stability of the excited-state 3pt fit (fit_three_excited.py) under the flow-radius cut.

    python3 excited_cut_scan.py -e cB211 -f std -t 17,25 -c 1.0,1.25,1.5

For every hadron, flow index in -t and factor c in -c, C3_2..C3_6 are fitted with
tau_cut = max(2, ceil(c * sqrt(8 t / a^2))) and R_inf = M00^(n) / [M00^(2) (-E_0)^(n-2)] is printed
with the chi2/dof of the correlated C3_n fit, and saved to mydata/<branch>/cut_scan/cut_scan_<ensemble>.pckl
as scan[hadron][flow index][c][n] = {'chi2', 'dof', 'tau_cut', 'R_inf' (n >= 3)}.  The branch must have been run with analysis/main.py first
(corr caches and 2pt fits); outside_region.py -r direct is needed only for hadrons with
fit_three_excited.OUTER_ARC set.
Run from code/misc; the modules of code/analysis are imported from ../analysis.
"""
import argparse
import math
import pickle
from pathlib import Path

import numpy as np

import sys
sys.path.append('../analysis')
import fit_three_excited as fx
import funcs as tp
import inputs
import preprocess_etmc
import reading_etmc


def main():
    parser = argparse.ArgumentParser(description='tau_cut scan of the excited-state 3pt fit.')
    parser.add_argument('-e', '--ensemble', type=str, required=True, metavar='', help='ensemble')
    parser.add_argument('-f', '--flow', type=str, required=True, metavar='', help='flow branch: std or ext')
    parser.add_argument('-t', '--taus', type=str, required=True, metavar='', help='comma-separated nominal flow indices')
    parser.add_argument('-c', '--factors', type=str, required=True, metavar='', help='comma-separated multiples of sqrt(8t)')
    args = parser.parse_args()
    taus = [int(value) for value in args.taus.split(',')]
    factors = [float(value) for value in args.factors.split(',')]

    class Args: pass
    Args.ensemble = args.ensemble
    Args.tech = 'bootstrap'
    Args.read2 = 'fast'
    Args.read3 = 'fast'
    Args.flow = args.flow
    params = inputs.cal_params(Args)
    data2, data3, metadata = reading_etmc.reading(params, 'fast', 'fast')
    data2, data3 = preprocess_etmc.preprocess(params, preprocess_etmc.resample_lists(params), data2, data3)
    spectra = Path('../%s/spectra/%s/results_two_%s_bootstrap.pckl' % (params['datadir']['mydata'], args.ensemble, args.ensemble))
    with open(spectra, 'rb') as dfile:
        result = pickle.load(dfile)[4]

    T = params['T']
    a = params['spacing']
    tsep_list = params['tsep_list']
    cross = params['flow_branch'] == 'std'
    outer = None
    if any(fx.OUTER_ARC[k] for k in params['key_3pt']):
        outer = fx.load_outer(params, data3, metadata)
    print('%s (%s): R_inf [chi2/dof of C3_n] for tau_cut = c sqrt(8t)' % (args.ensemble, args.flow))
    scan = {}
    for k in params['key_3pt']:
        scan[k] = {}
        E0 = np.asarray([result[k][ls][1] for ls in range(params['relen'])])
        priors, bounds = fx.priors_and_bounds(a, E0[0], cross)
        shift = fx.prior_shifts(params, k, len(priors))
        for tau_flow in taus:
            iflow = list(metadata['tau_list']).index(tau_flow)
            rows = {moment: '%-6s n=%d t/t0=%.1f' % (k, moment, tau_flow / 10) for moment in fx.MOMENTS}
            scan[k][tau_flow] = {}
            for factor in factors:
                scan[k][tau_flow][factor] = {}
                cut = max(2, math.ceil(factor * math.sqrt(8 * tau_flow / 10 * params['t0_over_a2'])))
                fits = {}
                for moment in fx.MOMENTS:
                    inside = {tsep: np.asarray(data3['%s-PDF-n_%d' % (k, moment)][tsep]).real[:, iflow, :] for tsep in tsep_list}
                    arc = None
                    if cross and fx.OUTER_ARC[k]:
                        arc = {tsep: outer[k][moment][tsep][tau_flow] for tsep in tsep_list}
                    y, tau, s = fx.fit_points(inside, arc, moment, E0, T, tsep_list, cut)
                    # Same rule as fit_three_excited: correlated unless the covariance is singular.
                    fits[moment] = fx.fit_one((y, tau, s, T, E0, priors, shift, bounds, cross, len(tau) < params['N'][k] - 1, params['tech']))
                for moment in fx.MOMENTS:
                    fit = fits[moment]
                    scan[k][tau_flow][factor][moment] = {'chi2': fit['chi2'], 'dof': fit['dof'], 'tau_cut': cut}
                    if moment == 2:
                        rows[moment] += '  c=%.2f cut %2d: chi2=%.1f/%d' % (factor, cut, fit['chi2'], fit['dof'])
                        continue
                    r_inf = fit['para'][:, 0] / (fits[2]['para'][:, 0] * (-E0) ** (moment - 2))
                    scan[k][tau_flow][factor][moment]['R_inf'] = r_inf
                    rows[moment] += '  c=%.2f cut %2d: R=%+.4f(%.4f) chi2=%.1f/%d' % (
                        factor, cut, tp.cal_mean(r_inf), tp.cal_err(r_inf, 'bootstrap'), fit['chi2'], fit['dof'])
            for moment in fx.MOMENTS:
                print(rows[moment], flush=True)
    outdir = Path('../%s/cut_scan' % params['datadir']['mydata'])
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / ('cut_scan_%s.pckl' % args.ensemble), 'wb') as dfile:
        pickle.dump(scan, dfile)


if __name__ == '__main__':
    main()
