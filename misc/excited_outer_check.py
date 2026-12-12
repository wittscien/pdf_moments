#!/opt/anaconda3/bin/python3
"""Effect of the outer arc on the excited-state 3pt fit (fit_three_excited.py), standard branch.

    python3 excited_outer_check.py -e cB211 -t 25

For every hadron, moment and flow index in -t, C3_n is fitted once with the points between source
and sink only and once with the outer arc added (separations T - t_s), with the tau_cut of the main
analysis.  Both fits are uncorrelated, since the covariance of up to 126 points cannot be estimated
on every ensemble (cD211 kaons: 60 configurations).  Printed: R_inf = M00^(n) / [M00^(2) (-E_0)^(n-2)] and the chi2/dof of the C3_n fit, and for
n = 2 the chi2/dof only.  The same numbers are saved to
../mydata/main/outside/<ensemble>/outer_check_<ensemble>_bootstrap.pckl as
check[hadron][flow index][moment]['inside' | 'joint'] -> {'R_inf' (n >= 3), 'chi2', 'dof'}.
Requires analysis/main.py and outside_region.py -r direct on this ensemble.
Run from code/misc; the modules of code/analysis are imported from ../analysis.
"""
import argparse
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
    parser = argparse.ArgumentParser(description='Outer arc in the excited-state 3pt fit.')
    parser.add_argument('-e', '--ensemble', type=str, required=True, metavar='', help='ensemble')
    parser.add_argument('-t', '--taus', type=str, required=True, metavar='', help='comma-separated nominal flow indices')
    args = parser.parse_args()
    taus = [int(value) for value in args.taus.split(',')]

    class Args: pass
    Args.ensemble = args.ensemble
    Args.tech = 'bootstrap'
    Args.read2 = 'fast'
    Args.read3 = 'fast'
    Args.flow = 'std'
    params = inputs.cal_params(Args)
    data2, data3, metadata = reading_etmc.reading(params, 'fast', 'fast')
    data2, data3 = preprocess_etmc.preprocess(params, preprocess_etmc.resample_lists(params), data2, data3)
    spectra = Path('../%s/spectra/%s/results_two_%s_bootstrap.pckl' % (params['datadir']['mydata'], args.ensemble, args.ensemble))
    with open(spectra, 'rb') as dfile:
        result = pickle.load(dfile)[4]
    outside_dir = Path('../%s/outside/%s' % (params['datadir']['mydata'], args.ensemble))
    saved = tp.fast_read(outside_dir / ('outside_%s.pckl' % args.ensemble))
    assert saved['T'] == params['T'] and saved['tsep_list'] == params['tsep_list']

    T = params['T']
    tsep_list = params['tsep_list']
    print('%s: R_inf [chi2/dof], inside only | with outer arc (s = %s)' % (args.ensemble, [T - tsep for tsep in tsep_list]))
    check = {}
    for k in params['key_3pt']:
        check[k] = {}
        E0 = np.asarray([result[k][ls][1] for ls in range(params['relen'])])
        priors, bounds = fx.priors_and_bounds(params['spacing'], E0[0], True)
        shift = fx.prior_shifts(params, k, len(priors))
        for tau_flow in taus:
            iflow = list(metadata['tau_list']).index(tau_flow)
            cut = fx.tau_cut(tau_flow / 10, params['t0_over_a2'])
            fits = {}
            for moment in fx.MOMENTS:
                inside = {tsep: np.asarray(data3['%s-PDF-n_%d' % (k, moment)][tsep]).real[:, iflow, :] for tsep in tsep_list}
                arc = {tsep: saved['C3'][k][moment][tsep][tau_flow] for tsep in tsep_list}
                for tsep in tsep_list:
                    assert np.array_equal(arc[tsep][:, :tsep + 1], inside[tsep]), (k, moment, tsep, tau_flow)
                for label, outer in (('inside', None), ('joint', arc)):
                    y, tau, s = fx.fit_points(inside, outer, moment, E0, T, tsep_list, cut)
                    fits[label, moment] = fx.fit_one((y, tau, s, T, E0, priors, shift, bounds, True, False, params['tech']))
            check[k][tau_flow] = {}
            for moment in fx.MOMENTS:
                check[k][tau_flow][moment] = {}
                row = '%-6s n=%d t/t0=%.1f cut %2d:' % (k, moment, tau_flow / 10, cut)
                for label in ('inside', 'joint'):
                    fit = fits[label, moment]
                    check[k][tau_flow][moment][label] = {'chi2': fit['chi2'], 'dof': fit['dof']}
                    if moment == 2:
                        row += '  %s chi2=%.1f/%d' % (label, fit['chi2'], fit['dof'])
                        continue
                    r_inf = fit['para'][:, 0] / (fits[label, 2]['para'][:, 0] * (-E0) ** (moment - 2))
                    check[k][tau_flow][moment][label]['R_inf'] = r_inf
                    row += '  %s %+.4f(%.4f) [%.1f/%d]' % (label, tp.cal_mean(r_inf), tp.cal_err(r_inf, 'bootstrap'), fit['chi2'], fit['dof'])
                print(row, flush=True)
    with open(outside_dir / ('outer_check_%s_bootstrap.pckl' % args.ensemble), 'wb') as dfile:
        pickle.dump(check, dfile)


if __name__ == '__main__':
    main()
