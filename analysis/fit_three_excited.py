"""Excited-state fit of the three-point functions, Eqs. (c3-spectral) and (c3-outside) of the note.

Every C3_n (n = 2..6) is fitted directly.  For the operator between source and sink the
source-sink distance is s = t_s and the operator time tau' = tau.  On the outer arc
(t_s < tau < T) charge conjugation gives C3_n(tau, t_s) = (-1)^n C3_n(tau - t_s, T - t_s), so
there s = T - t_s, tau' = tau - t_s, and the data are multiplied by (-1)^n.  In both regions

    y = (+-) C3_n exp(E_0 s) = M00 + sum_{k=1,2} Re Mk0 [exp(-Delta_k tau') + exp(-Delta_k (s - tau'))]
                               + Re X exp(-E_0 (T - 2 s)) [exp(-E_X tau') + exp(-E_X (s - tau'))].

Delta_1 is the lowest excitation; Delta_2 >= 1.2 GeV takes the residual overlap of the smeared
operator with source and sink, which a single term with Delta_1 cannot follow together with the
slow approach to the ground state (correlated chi2 of n = 2 on cB211: 179/16 -> 28/16, analysis
decision 2026-12-11).  M00, Re M10, Re M20 and Re X are linear and are eliminated by variable
projection; Delta_1, Delta_2 and E_X carry Gaussian priors.  On every resample except the central
one the prior means are shifted by a normal random number times the prior width (divided by
sqrt(N - 1) for N jackknife samples), the same numbers for all moments and flow times of a hadron,
so that the resampling error includes the prior uncertainty.  E_0 is the two-point energy of the
same resample.  The moment ratio is

    R_inf = M00^(n) / [M00^(2) (-E_0)^(n-2)].

The X term is present only for the APAP data (standard flow branch); the APAP+APP half-sum of the
extended branch cancels it.  The main fit uses only the points between source and sink (OUTER_ARC);
misc/excited_outer_check.py adds the outer arc as a cross-check.  Only points at least tau_cut from source
and sink are used, tau_cut = 1.5 times the flow radius sqrt(8t), and the data are averaged over the
two halves of each arc.  The fit is correlated, with the covariance of the points estimated from the
resamples (bootstrap or jackknife, params['tech']).  Where the number of points is not smaller than
N - 1 (N configurations of the hadron, or bins) the covariance is singular and only its diagonal is
used; unbinned this happens only for the cD211 kaons at t/t0 <= 0.2.
"""

import math
from multiprocessing import Pool
from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import funcs as tp
import inputs


HBARC_GEV_FM = 0.1973269804
# Gaussian priors of Delta_1 and Delta_2 [GeV], Eq. (excited-priors) of the note.
DELTA1_PRIOR_GEV = (0.8, 0.4)
DELTA2_PRIOR_GEV = (2.5, 1.5)
# Delta_1 >= 0.4 GeV (prior mean - 1 sigma), below the lowest multi-hadron gap 2 m_pi ~ 0.5 GeV.
# For Delta -> 0 an excited-state term becomes a constant, degenerate with M00.
DELTA1_MIN_GEV = 0.4
# Delta_2 >= 1.2 GeV keeps the second term above the first (prior means 0.8 and 2.5 GeV).
DELTA2_MIN_GEV = 1.2
# Lower bound of E_X and upper bound of all energies, in lattice units.
EX_MIN = 0.01
ENERGY_MAX = 3.0
# Starting points of the central-sample fit, as shifts of the nonlinear parameters
# [Delta_1, Delta_2, E_X] in units of their prior widths; the lowest chi2 is kept.
START_SHIFTS = ((0.0, 0.0, 0.0), (-0.75, -2 / 3, 0.0), (0.5, 2 / 3, -1.0))
# tau_cut in units of the flow radius sqrt(8t).  The heat kernel falls as exp(-r^2/4t), so the
# overlap with source/sink is e^-2 = 14% at r = sqrt(8t) and e^-4.5 = 1.1% at 1.5 sqrt(8t).
# With 1.25 sqrt(8t) the correlated chi2/dof on cB211 is 2-20, set by the points nearest to
# source and sink (analysis decision 2026-12-11).
FLOW_RADIUS_FACTOR = 1.5
MOMENTS = (2, 3, 4, 5, 6)
# Extended-branch fits (APAP+APP, five parameters) enter figures and extrapolation only with at
# least this many degrees of freedom.  With tau_cut = 1.5 sqrt(8t) this keeps t/t0 <= 3.3 on cA211
# and cB211 (9 points at 3.3, 6 at 3.7, 4 at 4.1).
EXT_MIN_DOF = 3
# Hadrons whose outer arc enters the fit (standard branch only).
# None: only the points between source and sink are fitted (analysis decision 2026-12-11; the pion
# X channel is not one state on the outer arc, misc/outside_app.py).  misc/excited_outer_check.py compares.
OUTER_ARC = {'pion': False, 'kaon': False, 'kaon_s': False}


def tau_cut(t_over_t0, t0_over_a2):
    """Smallest operator distance from source and sink, FLOW_RADIUS_FACTOR * sqrt(8t)."""
    return max(2, math.ceil(FLOW_RADIUS_FACTOR * math.sqrt(8 * t_over_t0 * t0_over_a2)))


def para_index(cross):
    """Columns of a fit's 'para': linear [M00, M10, M20, (X)] then nonlinear [Delta1, Delta2, (E_X)]."""
    names = ['M00', 'M10', 'M20'] + (['X'] if cross else []) + ['Delta1', 'Delta2'] + (['E_X'] if cross else [])
    return {name: i for i, name in enumerate(names)}


def priors_and_bounds(spacing, E0_central, cross):
    """Gaussian priors [(mean, width)] and (lower, upper) bounds of [Delta1, Delta2, (E_X)], lattice units."""
    to_lattice = spacing / HBARC_GEV_FM
    priors = [tuple(value * to_lattice for value in DELTA1_PRIOR_GEV), tuple(value * to_lattice for value in DELTA2_PRIOR_GEV)]
    lower = [DELTA1_MIN_GEV * to_lattice, DELTA2_MIN_GEV * to_lattice]
    upper = [ENERGY_MAX, ENERGY_MAX]
    if cross:
        priors.append((2 * E0_central, E0_central))
        lower.append(EX_MIN)
        upper.append(ENERGY_MAX)
    return priors, (lower, upper)


# Order of the hadrons in the seed of the prior shifts.
PRIOR_SEED_HADRONS = ('pion', 'kaon', 'kaon_s')


def prior_shifts(params, k, n_priors):
    """shift[resample, prior]: prior means on resample ls are mean + shift[ls] * width; shift[0] = 0.
    Normal numbers for the bootstrap.  The jackknife error of N samples is sqrt(N - 1) times their
    spread, so there the numbers are divided by sqrt(N - 1)."""
    rng = np.random.default_rng((params['seed'], PRIOR_SEED_HADRONS.index(k)))
    shift = rng.standard_normal((params['relen'], 3))[:, :n_priors]
    if params['tech'] == 'jackknife':
        shift /= math.sqrt(params['relen'] - 2)
    else:
        assert params['tech'] == 'bootstrap', params['tech']
    shift[0] = 0.0
    return shift


def shifted_priors(priors, shift):
    """Priors with their means moved by shift (in units of the widths)."""
    return [(mean + shift[i] * width, width) for i, (mean, width) in enumerate(priors)]


def load_outer(params, data3, metadata):
    """Full-circle C3 of misc/outside_region.py: C3[hadron][moment][tsep][flow index] -> [resample, T].

    Checks that it holds the same flow indices and, between source and sink, exactly the data of
    the main analysis (same configurations, sources and bootstrap samples)."""
    path = Path('../%s/outside/%s/outside_%s.pckl' % (params['datadir']['mydata'], params['ensemble'], params['ensemble']))
    saved = tp.fast_read(path)
    assert saved['taus'] == list(metadata['tau_list']), (saved['taus'], metadata['tau_list'])
    assert saved['T'] == params['T'] and saved['tsep_list'] == params['tsep_list']
    for k in params['key_3pt']:
        if not OUTER_ARC[k]:
            continue
        for moment in MOMENTS:
            for tsep in params['tsep_list']:
                inside = np.asarray(data3['%s-PDF-n_%d' % (k, moment)][tsep]).real
                for iflow, flow in enumerate(metadata['tau_list']):
                    assert np.array_equal(saved['C3'][k][moment][tsep][flow][:, :tsep + 1], inside[:, iflow, :]), (k, moment, tsep, flow)
    return saved['C3']


def fit_points(inside, outer, moment, E0, T, tsep_list, cut):
    """y[resample, point] at (tau', s), symmetrized on each arc, multiplied by exp(E_0 s).

    inside[tsep] -> [resample, tsep + 1]; outer[tsep] -> [resample, T] or None."""
    columns = []
    tau = []
    s = []
    for tsep in tsep_list:
        for t in range(cut, tsep // 2 + 1):
            columns.append((inside[tsep][:, t] + inside[tsep][:, tsep - t]) / 2 * np.exp(E0 * tsep))
            tau.append(t)
            s.append(tsep)
        if outer is None:
            continue
        s_out = T - tsep
        for t in range(cut, s_out // 2 + 1):
            columns.append((-1) ** moment * (outer[tsep][:, tsep + t] + outer[tsep][:, T - t]) / 2 * np.exp(E0 * s_out))
            tau.append(t)
            s.append(s_out)
    return np.column_stack(columns), np.asarray(tau, dtype=float), np.asarray(s, dtype=float)


def basis(tau, s, T, E0, nonlinear, cross):
    """Columns multiplying [M00, Re M10, Re M20, (Re X)]; nonlinear = [Delta1, Delta2, (E_X)]."""
    columns = [np.ones_like(tau)]
    for delta in nonlinear[:2]:
        columns.append(np.exp(-delta * tau) + np.exp(-delta * (s - tau)))
    if cross:
        ex = nonlinear[2]
        columns.append(np.exp(-E0 * (T - 2 * s)) * (np.exp(-ex * tau) + np.exp(-ex * (s - tau))))
    return np.column_stack(columns)


def model(tau, s, T, E0, para, cross):
    """(+-) C3_n exp(E_0 s); para as in para_index(cross)."""
    n_linear = 4 if cross else 3
    return basis(tau, s, T, E0, para[n_linear:], cross) @ np.asarray(para[:n_linear])


def solve_linear(y, whiten, tau, s, T, E0, nonlinear, cross):
    """Linear parameters at fixed energies; whiten = L^-1 with covariance = L L^T, so the
    residual vector squared is the correlated chi2."""
    design = whiten @ basis(tau, s, T, E0, nonlinear, cross)
    target = whiten @ y
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    return coef, design @ coef - target


def fit_sample(y, whiten, tau, s, T, E0, priors, bounds, cross, starts):
    """Fit from every starting point in starts and keep the lowest chi2 including the priors."""
    def residual(nonlinear):
        _, data_residual = solve_linear(y, whiten, tau, s, T, E0, nonlinear, cross)
        prior_residual = [(nonlinear[i] - priors[i][0]) / priors[i][1] for i in range(len(nonlinear))]
        return np.concatenate((data_residual, prior_residual))

    best = None
    for start in starts:
        fit = least_squares(residual, start, bounds=bounds)
        if best is None or fit.cost < best.cost:
            best = fit
    coef, data_residual = solve_linear(y, whiten, tau, s, T, E0, best.x, cross)
    para = np.concatenate((coef, best.x))
    return para, np.sum(data_residual ** 2)


def central_starts(priors, bounds):
    """START_SHIFTS applied to the priors, inside the bounds."""
    return [np.clip([prior[0] + shift[i] * prior[1] for i, prior in enumerate(priors)], bounds[0], bounds[1])
            for shift in START_SHIFTS]


def fit_one(job):
    """All resamples for one (hadron, moment, flow index)."""
    y, tau, s, T, E0_samples, priors, shift, bounds, cross, correlated, tech = job
    assert len(shift) == len(y) and not shift[0].any()
    # Covariance of the points from the resamples; diagonal if not correlated.
    cov = tp.cal_cov(y, tech)
    if not correlated:
        cov = np.diag(np.diag(cov))
    whiten = np.linalg.inv(np.linalg.cholesky(cov))
    para0, chi2 = fit_sample(y[0], whiten, tau, s, T, E0_samples[0], priors, bounds, cross, central_starts(priors, bounds))
    para = np.zeros((len(y), len(para0)))
    para[0] = para0
    nonlinear0 = para0[-len(priors):]
    for ls in range(1, len(y)):
        para[ls] = fit_sample(y[ls], whiten, tau, s, T, E0_samples[ls], shifted_priors(priors, shift[ls]), bounds, cross,
                              [nonlinear0])[0]
    return {'para': para, 'chi2': chi2, 'dof': len(tau) - len(para0), 'tau': tau, 's': s, 'cross': cross, 'correlated': correlated}


def fit_three_excited(params, data3, metadata, result, outer):
    """ratios[k][moment][flow index] -> R_inf samples (moment 3..6); details[k][moment][flow index]
    -> fit of C3_moment (moment 2..6) with 'R_inf' added for moment 3..6.  outer: load_outer() or None."""
    T = params['T']
    tsep_list = params['tsep_list']
    cross = params['flow_branch'] == 'std'
    assert (outer is not None) == any(OUTER_ARC[k] for k in params['key_3pt'])
    assert cross or outer is None

    jobs = []
    keys = []
    E0 = {}
    for k in params['key_3pt']:
        E0[k] = np.asarray([result[k][ls][1] for ls in range(params['relen'])])
        priors, bounds = priors_and_bounds(params['spacing'], E0[k][0], cross)
        shift = prior_shifts(params, k, len(priors))
        for moment in MOMENTS:
            data = {tsep: np.asarray(data3['%s-PDF-n_%d' % (k, moment)][tsep]).real for tsep in tsep_list}
            for iflow, tau_flow in enumerate(metadata['tau_list']):
                cut = tau_cut(tau_flow / 10, params['t0_over_a2'])
                inside = {tsep: data[tsep][:, iflow, :] for tsep in tsep_list}
                arc = None
                if cross and OUTER_ARC[k]:
                    arc = {tsep: outer[k][moment][tsep][tau_flow] for tsep in tsep_list}
                y, tau, s = fit_points(inside, arc, moment, E0[k], T, tsep_list, cut)
                # The covariance of N resampled units (configurations or bins) has rank <= N - 1.
                units = params['Nb'] if params['bin'] else params['N'][k]
                correlated = len(tau) < units - 1
                jobs.append((y, tau, s, T, E0[k], priors, shift, bounds, cross, correlated, params['tech']))
                keys.append((k, moment, tau_flow, cut, arc is not None))
    print('Excited-state 3pt fits: %d (hadron, moment, flow) correlators' % len(jobs), flush=True)
    with Pool(processes=os.cpu_count()) as pool:
        fits = pool.map(fit_one, jobs, chunksize=1)

    details = {k: {moment: {} for moment in MOMENTS} for k in params['key_3pt']}
    for (k, moment, tau_flow, cut, used_outer), fit in zip(keys, fits):
        fit['tau_cut'] = cut
        fit['outer'] = used_outer
        details[k][moment][tau_flow] = fit
    ratios = {k: {moment: {} for moment in MOMENTS[1:]} for k in params['key_3pt']}
    for k in params['key_3pt']:
        for moment in MOMENTS[1:]:
            for tau_flow in metadata['tau_list']:
                r_inf = details[k][moment][tau_flow]['para'][:, 0] / (details[k][2][tau_flow]['para'][:, 0] * (-E0[k]) ** (moment - 2))
                details[k][moment][tau_flow]['R_inf'] = r_inf
                ratios[k][moment][tau_flow] = r_inf

    plot_taus = {tau for tau in metadata['tau_list'] if tau % 5 == 0} | {metadata['tau_list'][-1]}
    for k in params['key_3pt']:
        for moment in MOMENTS[1:]:
            for tau_flow in sorted(plot_taus):
                iflow = list(metadata['tau_list']).index(tau_flow)
                plot_fit(params, data3, k, moment, tau_flow, iflow, details[k], E0[k])
    print_summary(params, details)
    return ratios, details


def ratio_data(data3, k, moment, iflow, E0, tsep):
    """R(tau) = C3_n / [C3_2 (-E_0)^(n-2)] between source and sink, tau = 0..t_s."""
    num = np.asarray(data3['%s-PDF-n_%d' % (k, moment)][tsep]).real[:, iflow, :]
    den = np.asarray(data3['%s-PDF-n_2' % k][tsep]).real[:, iflow, :]
    return num / (den * ((-E0) ** (moment - 2))[:, None])


def plot_fit(params, data3, k, moment, tau_flow, iflow, fits, E0):
    """Ratio data and the ratio of the two fitted correlators between source and sink.

    The outer arc, where it is fitted, is not drawn: there C3_2 changes sign near the sink and
    the source, and in the middle C3_n (n >= 5) is dominated by noise."""
    tech = params['tech']
    T = params['T']
    tsep_list = params['tsep_list']
    fit_n = fits[moment][tau_flow]
    fit_2 = fits[2][tau_flow]
    cut = fit_n['tau_cut']
    fig, axes = plt.subplots(1, 2, sharey=True, gridspec_kw={'width_ratios': [5, 0.9], 'wspace': 0.03})
    fig.set_size_inches(7.2, 4)
    ax, ax_inf = axes
    r_inf = fit_n['R_inf']
    inf_mean = tp.cal_mean(r_inf)
    inf_err = tp.cal_err(r_inf, tech)
    scale = inf_err
    for itsep, s in enumerate(tsep_list):
        color = inputs.clrscm(len(tsep_list), itsep)
        ratio = ratio_data(data3, k, moment, iflow, E0, s)
        x = np.arange(s + 1) - s / 2
        mean = tp.cal_mean(ratio)
        err = tp.cal_err(ratio, tech)
        used = (np.arange(s + 1) >= cut) & (np.arange(s + 1) <= s - cut)
        marker = 'o'
        label = r'$t_s = %d$' % s
        ax.errorbar(x[~used], mean[~used], yerr=err[~used], ls='None', marker=marker, ms=3, color=color, mec=color, capsize=1.5, fillstyle='none', alpha=0.15)
        ax.errorbar(x[used], mean[used], yerr=err[used], ls='None', marker=marker, ms=3, color=color, mec=color, capsize=1.5, fillstyle='none', label=label)
        ax_inf.errorbar(s, mean[s // 2], yerr=err[s // 2], ls='None', marker=marker, ms=3, color=color, mec=color, capsize=1.5, fillstyle='none')
        scale = max(scale, err[s // 2])
        if 2 * cut > s:
            continue
        tt = np.linspace(cut, s - cut, 100)
        ss = np.full_like(tt, s)
        curves = np.asarray([model(tt, ss, T, E0[ls], fit_n['para'][ls], fit_n['cross']) / (model(tt, ss, T, E0[ls], fit_2['para'][ls], fit_2['cross']) * (-E0[ls]) ** (moment - 2))
                             for ls in range(len(r_inf))])
        ax.fill_between(tt - s / 2, tp.cal_mean(curves) - tp.cal_err(curves, tech), tp.cal_mean(curves) + tp.cal_err(curves, tech), color=color, alpha=0.3, edgecolor='none')
    ax.axhspan(inf_mean - inf_err, inf_mean + inf_err, color='k', alpha=0.15, edgecolor='none', label=r'$R_\infty$')
    ax_inf.axhspan(inf_mean - inf_err, inf_mean + inf_err, color='k', alpha=0.15, edgecolor='none')
    ax.set_ylim([inf_mean - 12 * scale, inf_mean + 12 * scale])
    ax.set_xlim([-max(tsep_list) / 2 - 1, max(tsep_list) / 2 + 1])
    ax.set_xlabel(r'$\tau - s/2$')
    ax.set_ylabel(r'$\langle x^%d \rangle / \langle x \rangle$' % (moment - 1))
    outer_note = r'\quad \mathrm{(with\ outer\ arc)}' if fit_n['outer'] else ''
    ax.set_title(r'$\mathrm{Ens}=%s \quad %s \quad t/t_0=%.1f \quad \chi^2/\mathrm{dof}=%.0f/%d%s$' % (params['ensemble'], inputs.labels(k), tau_flow / 10, fit_n['chi2'], fit_n['dof'], outer_note), fontsize=12)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    ax_inf.set_xlabel(r'$s$')
    ax_inf.set_xticks(tsep_list)
    ax_inf.set_xlim([min(tsep_list) - 4, max(tsep_list) + 4])
    ax_inf.tick_params(axis='x', labelsize=7, rotation=90)
    plt.tight_layout()
    figdir = Path('../%s/fit_three_excited/%s' % (params['figures'], params['ensemble']))
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / ('result_%s_%s_moment%d_tf%d.pdf' % (params['ensemble'], k, moment, tau_flow)), transparent=True, bbox_inches='tight')
    tp.show_in_spyder()
    plt.close(fig)


def print_summary(params, details):
    tech = params['tech']
    gev = HBARC_GEV_FM / params['spacing']
    print('\nExcited-state fit summary (%s, %s): R_inf; per correlator Delta_1, Delta_2 [GeV], (E_X [GeV],) chi2/dof' % (params['ensemble'], params['flow_branch']))
    for k in details:
        for moment in MOMENTS:
            for tau_flow in sorted(details[k][moment]):
                if tau_flow % 5 != 0:
                    continue
                fit = details[k][moment][tau_flow]
                row = '  %-6s n=%d t/t0=%.1f outer=%d' % (k, moment, tau_flow / 10, fit['outer'])
                if moment > 2:
                    row += '  R=%.4f(%.4f)' % (tp.cal_mean(fit['R_inf']), tp.cal_err(fit['R_inf'], tech))
                index = para_index(fit['cross'])
                for name in ['Delta1', 'Delta2'] + (['E_X'] if fit['cross'] else []):
                    energy = fit['para'][:, index[name]] * gev
                    row += '  %s=%.2f(%.2f)' % (name, tp.cal_mean(energy), tp.cal_err(energy, tech))
                print(row + '  chi2/dof=%.1f/%d' % (fit['chi2'], fit['dof']))
