"""Print the LaTeX table rows of the note (ensembles, extrapolation) and the numbers behind its
figures (methods, gaps, outer; the figures are made by analysis/plot_results.py).

    cd note && python3 tables.py ensembles
                python3 tables.py methods 25
                python3 tables.py gaps cB211 10,15,20,25
                python3 tables.py outer 25
                python3 tables.py extrapolation

Reads ../mydata/{main,ext}/... and prints value(error) strings; nothing is written to the note
automatically.
"""
import pickle
import sys
from pathlib import Path

import gvar as gv
import numpy as np

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / 'analysis'))
import fit_three_excited as fx  # noqa: E402
import funcs as tp  # noqa: E402

HBARC_MEV_FM = 197.3269804
# SPACING = {'cA211': 0.0922, 'cB211': 0.0800, 'cC211': 0.0684, 'cD211': 0.0569}  # earlier analysis
SPACING = {'cA211': 0.09076, 'cB211': 0.07957, 'cC211': 0.06821, 'cD211': 0.05692}  # as analysis/inputs.py
STD = ['cA211', 'cB211', 'cC211', 'cD211']
EXT = ['cA211', 'cB211', 'cC211']
HADRONS = ['pion', 'kaon', 'kaon_s']


def load(path):
    with open(path, 'rb') as dfile:
        return pickle.load(dfile)


def fmt(samples):
    return gv.gvar(tp.cal_mean(samples), tp.cal_err(samples, 'bootstrap')).fmt()


def mass(result, k, ensemble):
    samples = np.asarray([result[k][ls][1] for ls in range(len(result[k]))]) * HBARC_MEV_FM / SPACING[ensemble]
    return fmt(samples)


def ensembles():
    print('% Ensemble table: N_cfg (pi, K_u, K_s), N_cfg ext, m_pi, m_K [MeV]')
    for ensemble in STD:
        metadata = load(CODE / 'mydata/main/corr' / ensemble / ('metadata_%s.pckl' % ensemble))
        result = load(CODE / 'mydata/main/spectra' / ensemble / ('results_two_%s_bootstrap.pckl' % ensemble))[4]
        ncfg = ', '.join(str(len(metadata['confs'][k])) for k in HADRONS)
        next_ = '--'
        if ensemble in EXT:
            metadata_ext = load(CODE / 'mydata/ext/corr' / ensemble / ('metadata_%s.pckl' % ensemble))
            next_ = str(len(metadata_ext['confs']['pion']))
        print('%s & %s & %s & %s & %s \\\\' % (ensemble, ncfg, next_, mass(result, 'pion', ensemble), mass(result, 'kaon', ensemble)))


def methods(tau):
    print('%% t/t0 = %.1f: plateau (largest tsep) vs excited-state fit, standard branch; ext = excited fit of APAP+APP' % (tau / 10))
    for k in HADRONS:
        for ensemble in STD:
            plateau = load(CODE / 'mydata/main/spectra' / ensemble / 'results_three_largest_tsep_bootstrap.pckl')
            excited = load(CODE / 'mydata/main/spectra' / ensemble / 'results_three_excited_bootstrap.pckl')
            details = load(CODE / 'mydata/main/spectra' / ensemble / 'details_three_excited_bootstrap.pckl')
            cells = []
            for n in range(3, 7):
                fit = details[k][n][tau]
                cells.append('%s & %s & %.0f/%d' % (fmt(plateau[k][n][tau]), fmt(excited[k][n][tau]), fit['chi2'], fit['dof']))
            print('%s & %s & %s \\\\' % (k, ensemble, ' & '.join(cells)))
            if k == 'pion' and ensemble in EXT:
                ext = load(CODE / 'mydata/ext/spectra' / ensemble / 'results_three_excited_bootstrap.pckl')
                details_ext = load(CODE / 'mydata/ext/spectra' / ensemble / 'details_three_excited_bootstrap.pckl')
                if tau in ext[k][3]:
                    cells = ['-- & %s & %.0f/%d' % (fmt(ext[k][n][tau]), details_ext[k][n][tau]['chi2'], details_ext[k][n][tau]['dof']) for n in range(3, 7)]
                    print('%s & %s ext & %s \\\\' % (k, ensemble, ' & '.join(cells)))


def gaps(ensemble, taus):
    print('%% Fitted Delta_1 / Delta_2 [GeV] on %s (standard branch, excited-state fit)' % ensemble)
    details = load(CODE / 'mydata/main/spectra' / ensemble / ('details_three_excited_bootstrap.pckl'))
    for k in HADRONS:
        for n in range(2, 7):
            cells = []
            for tau in taus:
                fit = details[k][n][tau]
                index = fx.para_index(fit['cross'])
                to_gev = HBARC_MEV_FM / 1000 / SPACING[ensemble]
                cells.append('%s / %s' % (fmt(fit['para'][:, index['Delta1']] * to_gev), fmt(fit['para'][:, index['Delta2']] * to_gev)))
            print('%s & %d & %s \\\\' % (k, n, ' & '.join(cells)))


def outer(tau):
    print('%% t/t0 = %.1f: excited-state fit of the kaons without / with the outer arc (analysis/excited_outer_check.py)' % (tau / 10))
    for k in ['kaon', 'kaon_s']:
        for ensemble in STD:
            check = load(CODE / 'mydata/main/outside' / ensemble / ('outer_check_%s_bootstrap.pckl' % ensemble))[k][tau]
            for label in ['inside', 'joint']:
                cells = ['%.0f/%d' % (check[2][label]['chi2'], check[2][label]['dof'])]
                for n in range(3, 7):
                    cells.append('%s [%.0f/%d]' % (fmt(check[n][label]['R_inf']), check[n][label]['chi2'], check[n][label]['dof']))
                print('%s & %s & %s & %s \\\\' % (k, ensemble, label, ' & '.join(cells)))
    for ensemble in STD:
        check = load(CODE / 'mydata/main/outside' / ensemble / ('outer_check_%s_bootstrap.pckl' % ensemble))['pion'][tau]
        print('%% pion %s chi2/dof n=2..6 inside | joint: %s | %s' % (ensemble, ', '.join('%.0f/%d' % (check[n]['inside']['chi2'], check[n]['inside']['dof']) for n in range(2, 7)),
                                                                     ', '.join('%.0f/%d' % (check[n]['joint']['chi2'], check[n]['joint']['dof']) for n in range(2, 7))))


def extrapolation():
    summary = load(CODE / 'mydata/main/extrapolation/extrapolation_bootstrap.pckl')
    for method in summary:
        for variant, limits in summary[method]['limits'].items():
            print('%% %s / %s: t -> 0 limits (matched)' % (method, variant))
            for k in limits:
                cells = []
                for n in range(3, 7):
                    cells.append(fmt(limits[k][n]))
                chi = ''
                if variant == 'default':
                    chi = '  % chi2/dof: ' + ', '.join('%.1f/%d' % (summary[method]['flow_fits'][k][n]['fit']['chi2'], summary[method]['flow_fits'][k][n]['fit']['dof']) for n in range(3, 7))
                print('%s & %s \\\\%s' % (k, ' & '.join(cells), chi))
        print('%% %s: PDF fits alpha, beta, chi2/dof' % method)
        for k, pdf in summary[method]['pdf'].items():
            print('%s: alpha %s beta %s chi2/dof %.1f/%d' % (k, fmt(pdf['alpha']), fmt(pdf['beta']), pdf['chi2'], pdf['dof']))


if __name__ == '__main__':
    part = sys.argv[1]
    if part == 'ensembles':
        ensembles()
    elif part == 'methods':
        methods(int(sys.argv[2]))
    elif part == 'gaps':
        gaps(sys.argv[2], [int(value) for value in sys.argv[3].split(',')])
    elif part == 'outer':
        outer(int(sys.argv[2]))
    elif part == 'extrapolation':
        extrapolation()
    else:
        raise ValueError(part)
