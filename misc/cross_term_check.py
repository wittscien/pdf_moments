#!/opt/anaconda3/bin/python3
"""Measure the thermal cross terms where the standard and extended flow branches overlap.

At t/t0 = 2.5 cB211 and cC211 have both the APAP ratio (standard branch) and the
APAP+APP half-sum (extended branch), in which the cross terms cancel (note,
Sec. "Spectral decomposition of the three-point ratio").  Their difference at fixed
(tau, ts) is a direct estimate of the cross-term contribution to the APAP ratio.

Both branches are restricted to their common configurations and resampled with the same
list, so the difference is a paired estimate.  Both use the central pion mass
of the standard 2pt fit in (-m)^(n-2), which cancels in the relative difference.

    python3 cross_term_check.py -e cB211 -i 25

Both branches must have been run with analysis/main.py first (corr caches and 2pt fits).
Run from code/misc; the modules of code/analysis are imported from ../analysis.
"""
import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.append('../analysis')
import funcs as tp
import inputs
import preprocess_etmc
import reading_etmc


def branch_params(ensemble, flow):
    class Args: pass
    Args.ensemble = ensemble
    Args.tech = 'bootstrap'
    Args.read2 = 'fast'
    Args.read3 = 'fast'
    Args.flow = flow
    return inputs.cal_params(Args)


def pion_ratios(params, data2, data3, metadata, keep, relists, mass, flow_index):
    """R[moment][tsep] -> [resample, tsep + 1] on the configurations keep."""
    data2 = {'pion': data2['pion'][keep]}
    data3 = {key: {dt: value[dt][keep] for dt in value} for key, value in data3.items() if key.startswith('pion-')}
    params['N'] = {'pion': len(keep)}
    _, data3 = preprocess_etmc.preprocess(params, relists, data2, data3)
    iflow = metadata['tau_list'].index(flow_index)
    R = {}
    for moment in range(3, 7):
        R[moment] = {}
        for tsep in params['tsep_list']:
            numerator = data3['pion-PDF-n_%d' % moment][tsep][:, iflow, :]
            denominator = data3['pion-PDF-n_2'][tsep][:, iflow, :]
            R[moment][tsep] = numerator / (denominator * (-mass) ** (moment - 2))
    return R


def main():
    parser = argparse.ArgumentParser(description='APAP minus (APAP+APP)/2 at a common flow time.')
    parser.add_argument('-e', '--ensemble', type=str, required=True, metavar='', help='ensemble with both branches')
    parser.add_argument('-i', '--index', type=int, required=True, metavar='', help='nominal flow index (t/t0 = index/10)')
    args = parser.parse_args()

    params_std = branch_params(args.ensemble, 'std')
    params_ext = branch_params(args.ensemble, 'ext')
    data2_std, data3_std, metadata_std = reading_etmc.reading(params_std, 'fast', 'fast')
    data2_ext, data3_ext, metadata_ext = reading_etmc.reading(params_ext, 'fast', 'fast')
    confs_std = metadata_std['confs']['pion']
    confs_ext = metadata_ext['confs']['pion']
    common = sorted(set(confs_std) & set(confs_ext))
    keep_std = np.asarray([confs_std.index(conf) for conf in common])
    keep_ext = np.asarray([confs_ext.index(conf) for conf in common])

    spectra = Path('../%s/spectra/%s/results_two_%s_bootstrap.pckl' % (params_std['datadir']['mydata'], args.ensemble, args.ensemble))
    with open(spectra, 'rb') as dfile:
        mass = pickle.load(dfile)[4]['pion'][0][1]
    params_std['N'] = {'pion': len(common)}
    relists = preprocess_etmc.resample_lists(params_std)
    std = pion_ratios(params_std, data2_std, data3_std, metadata_std, keep_std, relists, mass, args.index)
    ext = pion_ratios(params_ext, data2_ext, data3_ext, metadata_ext, keep_ext, relists, mass, args.index)
    tsep_list = params_std['tsep_list']
    tech = params_std['tech']

    print('%s t/t0=%.1f, %d common configurations (std %d, ext %d)' % (args.ensemble, args.index / 10, len(common), len(confs_std), len(confs_ext)))
    print('pion ratio averaged over the central window |tau - ts/2| <= 2; diff = APAP - half-sum (paired)')
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    windows = {}
    for ax, moment in zip(axes.flat, sorted(std)):
        windows[moment] = {}
        for itsep, tsep in enumerate(tsep_list):
            color = inputs.clrscm(len(tsep_list), itsep)
            x = np.arange(tsep + 1) - tsep / 2
            diff = std[moment][tsep] - ext[moment][tsep]
            ax.errorbar(x, tp.cal_mean(diff), yerr=tp.cal_err(diff, tech), ls='None', marker='o', ms=3, color=color, mec=color, capsize=1.5,
                        fillstyle='none', label=r'$t_{\mathrm{sep}}=%d$' % tsep)
            window = slice(tsep // 2 - 2, tsep // 2 + 3)
            a = np.mean(std[moment][tsep][:, window], axis=1)
            b = np.mean(ext[moment][tsep][:, window], axis=1)
            windows[moment][tsep] = {'APAP': a, 'half-sum': b}
            print('  n=%d ts=%d  APAP %+.4f(%.4f)  half-sum %+.4f(%.4f)  diff %+.4f(%.4f)' % (
                moment, tsep, tp.cal_mean(a), tp.cal_err(a, tech), tp.cal_mean(b), tp.cal_err(b, tech), tp.cal_mean(a - b), tp.cal_err(a - b, tech)))
        ax.axhline(0, color='k', lw=0.8)
        scale = max(np.max(tp.cal_err(std[moment][tsep] - ext[moment][tsep], tech)[tsep // 2 - 4: tsep // 2 + 5]) for tsep in tsep_list)
        ax.set_ylim(-6 * scale, 6 * scale)
        ax.set_xlabel(r'$\tau - t_{\mathrm{sep}}/2$')
        ax.set_ylabel(r'$R_%d^{\rm APAP}-R_%d^{\rm (APAP+APP)/2}$' % (moment, moment))
        ax.set_title(r'$n=%d$' % moment, fontsize=11)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle(r'%s, $\pi$, $t/t_0=%.1f$: cross-term contribution to the APAP ratio (%d common configurations)' % (
        args.ensemble, args.index / 10, len(common)), fontsize=11)
    plt.tight_layout()
    figdir = Path('../figures/ext/cross_term')
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / ('cross_term_%s_tf%d.pdf' % (args.ensemble, args.index)), transparent=True)
    plt.close(fig)
    # Window averages |tau - ts/2| <= 2: windows[n][ts] = {'APAP', 'half-sum'} samples.
    outdir = Path('../%s/cross_term' % params_ext['datadir']['mydata'])
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / ('cross_term_%s_tf%d.pckl' % (args.ensemble, args.index)), 'wb') as dfile:
        pickle.dump({'common': len(common), 'windows': windows}, dfile)


if __name__ == '__main__':
    main()
