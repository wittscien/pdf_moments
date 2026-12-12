from pathlib import Path
import gvar as gv
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
import funcs as tp
import matching


def fit_function(x, para):
    [a, b] = para
    return a + b * x


def chi(para, data, Linv, x):
    chi_now = np.array([])
    for k in data.keys():
        row = data[k] - fit_function(x,para)
        chi_now = np.concatenate((chi_now,np.dot(Linv[k],row)))
    return chi_now


def fitting(x, samples, correlated):
    tech = 'bootstrap'
    x = np.asarray(x, dtype=float)
    samples = np.asarray(samples, dtype=float)
    # Use the straight-line fit to the central sample as the common bootstrap initial value.
    prior = np.polyfit(x,samples[0],1)[::-1]
    cov = tp.cal_cov(samples,tech)
    if not correlated:
        cov_diag = np.diag(cov)
        cov_diag = np.where(cov_diag == 0,1e-32,cov_diag)
        cov = np.diag(cov_diag)
    Linv = {'data': np.linalg.inv(np.linalg.cholesky(cov))}
    result = {}
    para_matrix = np.zeros([len(samples),len(prior)])
    for ls in range(len(samples)):
        redata = {'data': samples[ls]}
        result[ls] = least_squares(chi,prior,args=(redata,Linv,x))
        para_matrix[ls] = result[ls].x
    result_para = {}
    result_para['samples'] = para_matrix
    result_para['mean'] = tp.cal_mean(para_matrix)
    result_para['err'] = tp.cal_err(para_matrix,tech)
    result_para['chi2'] = np.sum(result[0].fun ** 2)
    result_para['dof'] = len(samples[0]) - len(prior)
    return result_para


# SQRT_T0_FM = 0.14389  # earlier analysis; t0/a^2 now comes from inputs.py
ENSEMBLE_COLOR = {'cA211': '#4477AA', 'cB211': '#228833', 'cC211': '#CC6677', 'cD211': '#AA3377'}
ENSEMBLE_MARKER = {'cA211': 'o', 'cB211': 's', 'cC211': '^', 'cD211': 'v'}


def a2_over_t0(params, ensemble):
    # a^2/t0 = 1/(t0/a^2), with the ETMC spacings and sqrt(t0) of inputs.py.
    # return (params[ensemble]['spacing'] / SQRT_T0_FM) ** 2  # earlier analysis
    return 1 / params[ensemble]['t0_over_a2']


def continuum_extrapolation(params, data, ensembles, fit_range, correlated, figdir, label):
    """Linear continuum limit in a^2/t0 at every nominal flow index shared by the fitted ensembles.

    data[ensemble][k][moment][tau] -> [resample] (unmatched ratios).  Returns
    result[k][moment][tau] -> continuum samples and the per-flow fit details.
    """
    tech = 'bootstrap'
    data_color = '#3C5488'
    fit_color = '#E64B35'
    figdir = Path(figdir) / 'continuum'
    figdir.mkdir(parents=True, exist_ok=True)
    result = {}
    details = {}

    hadrons = [k for k in data[ensembles[0]] if all(k in data[ensemble] for ensemble in ensembles)]
    for k in hadrons:
        result[k] = {}
        details[k] = {}
        for moment in sorted(data[ensembles[0]][k].keys()):
            result[k][moment] = {}
            details[k][moment] = {}
            selected = [ensemble for ensemble in ensembles if ensemble in fit_range[k][moment]]
            tf_list = sorted(set.intersection(*[set(data[ensemble][k][moment]) for ensemble in selected]))
            for tf in tf_list:
                ensemble_list = [ensemble for ensemble in ensembles if tf in data[ensemble][k][moment]]
                x = np.asarray([a2_over_t0(params, ensemble) for ensemble in ensemble_list])
                data_matrix = np.column_stack([data[ensemble][k][moment][tf] for ensemble in ensemble_list])
                fit_index = np.asarray([i for i, ensemble in enumerate(ensemble_list) if ensemble in selected], dtype=int)
                result_para = fitting(x[fit_index], data_matrix[:, fit_index], correlated)
                result[k][moment][tf] = np.asarray([fit_function(0, para) for para in result_para['samples']])
                details[k][moment][tf] = {'t_over_t0': tf / 10, 'ensembles': ensemble_list, 'a2_over_t0': x, 'samples': data_matrix, 'fit_indices': fit_index, 'fit': result_para}

            # Plot the continuum extrapolations.
            ncols = 5
            nrows = int(np.ceil(len(tf_list) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.8 * nrows), squeeze=False)
            axes = axes.reshape(-1)
            for axis, tf in zip(axes, tf_list):
                result_now = details[k][moment][tf]
                x = result_now['a2_over_t0']
                mean = tp.cal_mean(result_now['samples'])
                err = tp.cal_err(result_now['samples'], tech)
                fit_index = result_now['fit_indices']
                data_fit_mask = np.zeros(len(x), dtype=bool)
                data_fit_mask[fit_index] = True
                for i, ensemble in enumerate(result_now['ensembles']):
                    axis.errorbar([x[i]], [mean[i]], yerr=[err[i]], ls='None', marker=ENSEMBLE_MARKER[ensemble], color=ENSEMBLE_COLOR[ensemble], mec=ENSEMBLE_COLOR[ensemble], alpha=1 if data_fit_mask[i] else 0.25, capsize=2, fillstyle='none')
                result_para = result_now['fit']
                continuum_mean = tp.cal_mean(result[k][moment][tf])
                continuum_err = tp.cal_err(result[k][moment][tf], tech)
                fit_x = np.unique(np.concatenate((np.linspace(0, max(x) * 1.15, 100), [min(x[fit_index]), max(x[fit_index])])))
                recon_matrix = np.asarray([fit_function(fit_x, para) for para in result_para['samples']])
                fit_mean = tp.cal_mean(recon_matrix)
                fit_err = tp.cal_err(recon_matrix, tech)
                fit_mask = (fit_x >= min(x[fit_index])) & (fit_x <= max(x[fit_index]))
                axis.fill_between(fit_x, fit_mean - fit_err, fit_mean + fit_err, color=fit_color, alpha=0.20, edgecolor='none')
                axis.fill_between(fit_x[fit_mask], fit_mean[fit_mask] - fit_err[fit_mask], fit_mean[fit_mask] + fit_err[fit_mask], color=fit_color, alpha=0.45, edgecolor='none')
                axis.errorbar([0], [continuum_mean], yerr=[continuum_err], marker='s', markersize=6, color='k', capsize=2)
                axis.set_title(r'$t_f/t_0=%.1f$' % (tf / 10), fontsize=9)
                axis.set_xlabel(r'$a^2/t_0$')
                axis.set_ylabel(r'$\langle x^{%d}\rangle/\langle x\rangle$' % (moment - 1))
                ymin = min(np.min(mean - err), np.min(fit_mean - fit_err), continuum_mean - continuum_err)
                ymax = max(np.max(mean + err), np.max(fit_mean + fit_err), continuum_mean + continuum_err)
                ypad = 0.05 * max(ymax - ymin, np.finfo(float).eps)
                axis.set_ylim([ymin - ypad, ymax + ypad])
                axis.tick_params(axis='both', direction='in', labelsize=8)
                axis.spines['top'].set_visible(False)
                axis.spines['right'].set_visible(False)
            for axis in axes[len(tf_list):]:
                axis.axis('off')
            fig.tight_layout()
            fig.savefig(figdir / ('ratio_%s_moment%d%s.pdf' % (k, moment, label)), transparent=True)
            tp.show_in_spyder()
            plt.close(fig)
    return result, details


def matched(samples, tau, moment):
    """Apply the NNLO factor zeta_2/zeta_n to F_n/F_2 at the nominal flow index."""
    return samples * matching.ratio_factor(tau, moment, 2)


def flow_extrapolation(continuum, data, ensembles, fit_range, correlated, figdir, extra, label):
    """Matched continuum ratios versus t/t0 and a linear fit in the selected window.

    continuum[k][moment][tau] and data[ensemble][k][moment][tau] are the standard-flow
    results.  extra is None or {'continuum': ..., 'data': ..., 'ensembles': [...]} with
    the extended-flow (APAP+APP) pion results; its points are plotted and may enter the
    fit if the window reaches t/t0 > 2.5.
    fit_range[k][moment] = (t/t0 min, t/t0 max).
    """
    tech = 'bootstrap'
    continuum_color = '#332288'
    extra_color = '#117733'
    fit_color = '#EE7733'
    figdir = Path(figdir) / 'flow'
    figdir.mkdir(parents=True, exist_ok=True)
    result = {}
    fits = {}
    for k in continuum:
        result[k] = {}
        fits[k] = {}
        for moment in sorted(continuum[k]):
            # Collect matched continuum points from both branches; zero flow has no matching.
            points = [('std', tau) for tau in sorted(continuum[k][moment]) if tau > 0]
            if extra is not None and k in extra['continuum']:
                points += [('ext', tau) for tau in sorted(extra['continuum'][k][moment])]
            source = {'std': continuum, 'ext': extra['continuum'] if extra is not None else None}
            x = np.asarray([tau / 10 for _, tau in points])
            data_matrix = np.column_stack([matched(source[branch][k][moment][tau], tau, moment) for branch, tau in points])
            lo, hi = fit_range[k][moment]
            fit_index = np.asarray([i for i, xi in enumerate(x) if lo - 1e-9 <= xi <= hi + 1e-9], dtype=int)
            result_para = fitting(x[fit_index], data_matrix[:, fit_index], correlated)
            result[k][moment] = np.asarray([fit_function(0, para) for para in result_para['samples']])
            fits[k][moment] = {'x': x, 'points': points, 'samples': data_matrix, 'fit_indices': fit_index, 'fit': result_para}

            # Plot the flow-time extrapolation.
            mean = tp.cal_mean(data_matrix)
            err = tp.cal_err(data_matrix, tech)
            limit_mean = tp.cal_mean(result[k][moment])
            limit_err = tp.cal_err(result[k][moment], tech)
            in_fit = np.zeros(len(x), dtype=bool)
            in_fit[fit_index] = True
            is_ext = np.asarray([branch == 'ext' for branch, _ in points])

            fig, ax = plt.subplots(figsize=(6.4, 4))
            yrange_points = []
            # Finite-a matched data; faded outside the fit window.
            for ensemble_set, branch_data, branch, fill in [(ensembles, data, 'std', 'none'), (extra['ensembles'] if extra is not None else [], extra['data'] if extra is not None else {}, 'ext', 'full')]:
                for ensemble in ensemble_set:
                    if k not in branch_data[ensemble]:
                        continue
                    taus = [tau for tau in sorted(branch_data[ensemble][k][moment]) if tau > 0]
                    ex = np.asarray(taus) / 10
                    em = np.column_stack([matched(branch_data[ensemble][k][moment][tau], tau, moment) for tau in taus])
                    ey = tp.cal_mean(em)
                    eyerr = tp.cal_err(em, tech)
                    mask = (ex >= lo - 1e-9) & (ex <= hi + 1e-9)
                    style = dict(ls='None', marker=ENSEMBLE_MARKER[ensemble], markersize=3.5 if branch == 'ext' else 4, color=ENSEMBLE_COLOR[ensemble], mec=ENSEMBLE_COLOR[ensemble], capsize=2, fillstyle=fill)
                    ax.errorbar(ex[~mask], ey[~mask], yerr=eyerr[~mask], alpha=0.12, zorder=1, **style)
                    ax.errorbar(ex[mask], ey[mask], yerr=eyerr[mask], alpha=0.75, zorder=2, label=ensemble if branch == 'std' else None, **style)
                    if mask.any():
                        yrange_points += [np.min(ey[mask] - eyerr[mask]), np.max(ey[mask] + eyerr[mask])]
            for branch_mask, color, marker, text in [(~is_ext, continuum_color, 'D', r'$a^2\to 0$'), (is_ext, extra_color, 'D', r'$a^2\to 0$, APAP+APP')]:
                faded = branch_mask & ~in_fit
                used = branch_mask & in_fit
                ax.errorbar(x[faded], mean[faded], yerr=err[faded], ls='None', marker=marker, markersize=4.5, color=color, mec=color, capsize=2, fillstyle='none', alpha=0.25, zorder=2, label=None if used.any() else (text if faded.any() else None))
                ax.errorbar(x[used], mean[used], yerr=err[used], ls='None', marker=marker, markersize=4.5, color=color, mec=color, capsize=2, fillstyle='none', zorder=3, label=text if used.any() else None)
            fit_x = np.unique(np.concatenate((np.linspace(0, max(x), 200), [x[fit_index[0]], x[fit_index[-1]]])))
            recon_matrix = np.asarray([fit_function(fit_x, para) for para in result_para['samples']])
            fit_mean = tp.cal_mean(recon_matrix)
            fit_err = tp.cal_err(recon_matrix, tech)
            fit_mask = (fit_x >= x[fit_index[0]]) & (fit_x <= x[fit_index[-1]])
            ax.fill_between(fit_x, fit_mean - fit_err, fit_mean + fit_err, color=fit_color, alpha=0.20, edgecolor='none')
            ax.fill_between(fit_x[fit_mask], fit_mean[fit_mask] - fit_err[fit_mask], fit_mean[fit_mask] + fit_err[fit_mask], color=fit_color, alpha=0.45, edgecolor='none', label='flow fit')
            ax.errorbar([0], [limit_mean], yerr=[limit_err], marker='P', markersize=7, color='k', capsize=2, label=r'$t_f\to 0$', zorder=4)
            ax.set_xlabel(r'$t_f/t_0$')
            ax.set_ylabel(r'$\langle x^{%d}\rangle/\langle x\rangle$' % (moment - 1))
            # Set the y range from the fit region so noisy unused points do not compress the plot.
            ymin = min(yrange_points + [np.min(mean[fit_index] - err[fit_index]), np.min(fit_mean - fit_err), limit_mean - limit_err])
            ymax = max(yrange_points + [np.max(mean[fit_index] + err[fit_index]), np.max(fit_mean + fit_err), limit_mean + limit_err])
            yrange = max(ymax - ymin, np.finfo(float).eps)
            ax.set_ylim([ymin - 0.15 * yrange, ymax + 0.35 * yrange])
            ax.tick_params(axis='both', direction='in')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.legend(frameon=False, ncol=3, fontsize=7, loc='upper right')
            fig.tight_layout()
            fig.savefig(figdir / ('ratio_%s_moment%d%s.pdf' % (k, moment, label)), transparent=True)
            tp.show_in_spyder()
            plt.close(fig)

    print('\nFlow-time extrapolation %s' % label)
    for k in result:
        print('  %s' % k)
        for moment in sorted(result[k]):
            limit_mean = tp.cal_mean(result[k][moment])
            limit_err = tp.cal_err(result[k][moment], tech)
            chi2 = fits[k][moment]['fit']['chi2']
            dof = fits[k][moment]['fit']['dof']
            print('    <x^%d>/<x>  %12s   chi2/dof = %.2f/%d' % (moment - 1, repr(gv.gvar(limit_mean, limit_err)), chi2, dof))
    return result, fits
