import numpy as np
import funcs as tp
import inputs
import fitting_ranges


def fit_three(params, xR, R, metadata, result):
    fit_range = fitting_ranges.ranges_three[params['ensemble']]

    three_name = '%s'%(params['ensemble'])
    three_dir = '%s'%(params['ensemble'])
    tau_list = metadata['tau_list']
    # Plot only every fifth flow index (and the last one); all flow indices are fitted.
    plot_taus = {tau for tau in tau_list if tau % 5 == 0} | {tau_list[-1]}

    result_3pt_chi2dof = {}
    result_3pt = {}
    result_stability = {}
    for k in R.keys():
        print('Fitting 3pt %s' % k)
        result_3pt_chi2dof[k] = {}
        result_3pt[k] = {}
        result_stability[k] = {}
        for moment in range(3, 7):
            result_3pt_chi2dof[k][moment] = {}
            result_3pt[k][moment] = {}
            result_stability[k][moment] = {}
            for tf in tau_list:
                result_3pt_chi2dof[k][moment][tf] = {}
                result_3pt[k][moment][tf] = {}
                result_stability[k][moment][tf] = {}
                params['stability'] = {}
                for tsep in params['tsep_list']:
                    print('  moment=%d, tf=%d, tsep=%d' % (moment,tf,tsep))
                    middle = tsep // 2
                    prior = {'C': R[k][moment][tf][tsep][0][middle]}
                    params['mtype'] = mtype = 'const'
                    params['prior'] = [prior['C']]

                    selected = {'n': {k: fit_range[k][0]}, 'tins': {k: fit_range[k][1][tsep]}}
                    fit_n = selected['n'][k]
                    # For temp speed
                    # params['tins'] = {fit_n: {k: [0, tsep // 8]}}
                    # params['tins'] = {fit_n: {k: [0, 1]}}
                    params['tins'] = {fit_n: {k: [0, selected['tins'][k]]}}
                    params['tf'] = tf
                    params['tsep'] = tsep
                    params['moment'] = moment
                    R_onlyone = {k: np.copy(R[k][moment][tf][tsep])}
                    result_chi2dof, result_good = tp.fitting_3pt(prior,params,R_onlyone,mtype,selected,correlated=True)

                    result_3pt_chi2dof[k][moment][tf][tsep] = result_chi2dof
                    result_3pt[k][moment][tf][tsep] = result_good
                    result_stability[k][moment][tf][tsep] = params['stability'][k]

                if tf not in plot_taus:
                    continue
                params_plot = dict(params)
                params_plot['moment'] = moment
                selected_plot = {'n': {k: fit_range[k][0]}, 'tins': {k: fit_range[k][1]}}
                data_plot = {tsep: R[k][moment][tf][tsep] for tsep in params['tsep_list']}
                result_plot = {tsep: result_3pt[k][moment][tf][tsep] for tsep in params['tsep_list']}
                stability_plot = {tsep: result_stability[k][moment][tf][tsep] for tsep in params['tsep_list']}
                chi2_plot = {tsep: result_3pt_chi2dof[k][moment][tf][tsep] for tsep in params['tsep_list']}
                tp.plot_stability_3pt(k,params_plot,selected_plot,stability_plot,chi2_plot,tit=r'$\mathrm{Ens}=%s \quad %s$'%(params['ensemble'],inputs.labels(k)),sv='%s_%s_moment%d_tf%d'%(three_name,k,moment,tf),figdir='fit_three/%s'%(three_dir))
                tp.plot_result_3pt(k,data_plot,params_plot,selected_plot,result_plot,tit=r'$\mathrm{Ens}=%s \quad %s$'%(params['ensemble'],inputs.labels(k)),sv='%s_%s_moment%d_tf%d'%(three_name,k,moment,tf),figdir='fit_three/%s'%(three_dir))

    return result_3pt_chi2dof, result_3pt
