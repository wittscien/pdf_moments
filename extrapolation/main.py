#!/opt/anaconda3/bin/python3
# Author: Haobo Yan
#%%
import pickle
import sys
from pathlib import Path

sys.path.append('../analysis')

import extrapolate
import fit_three_excited as fx
import fitting_ranges
import funcs as tp
import reading
import reconstruction

#%%
if __name__ == '__main__':
    ensembles = ['cA211', 'cB211', 'cC211', 'cD211']
    # Extended flow (t/t0 = 2.5-5.0, APAP+APP, pion only) exists for A, B and C.
    ext_ensembles = ['cA211', 'cB211', 'cC211']
    tech = 'bootstrap'
    # 3pt methods: 'plateau' = constant fit at the largest tsep; 'excited' = simultaneous
    # multi-tsep fit with excited states and cross terms (analysis/fit_three_excited.py).
    methods = {
        'plateau': {'file': 'results_three_largest_tsep_%s.pckl', 'label': ''},
        'excited': {'file': 'results_three_excited_%s.pckl', 'label': '_excited'},
    }

    figure_root = Path('../figures/extrapolation')
    output_root = Path('../mydata/main/extrapolation')
    output_root.mkdir(parents=True, exist_ok=True)

    #%%
    summary = {}
    for method, spec in methods.items():
        label = spec['label']
        [params, metadata, data] = reading.reading(ensembles, tech, '../mydata/main/spectra', '../mydata/main/corr', flow='std', result_name=spec['file'])
        [params_ext, metadata_ext, data_ext] = reading.reading(ext_ensembles, tech, '../mydata/ext/spectra', '../mydata/ext/corr', flow='ext', result_name=spec['file'])
        if method == 'excited':
            # Extended-branch fits with fewer than fx.EXT_MIN_DOF degrees of freedom are dropped
            # (t/t0 > 3.3 on cA211 and cB211).
            for ensemble in ext_ensembles:
                details = tp.fast_read(Path('../mydata/ext/spectra') / ensemble / ('details_three_excited_%s.pckl' % tech))
                data_ext[ensemble] = {k: {moment: {tau: samples for tau, samples in by_tau.items() if details[k][moment][tau]['dof'] >= fx.EXT_MIN_DOF}
                                          for moment, by_tau in by_moment.items()} for k, by_moment in data_ext[ensemble].items()}

        continuum_correlated = True
        continuum, continuum_details = extrapolate.continuum_extrapolation(params, data, ensembles, fitting_ranges.ranges_continuum, continuum_correlated, figure_root, label=label)
        continuum_ext, continuum_ext_details = extrapolate.continuum_extrapolation(params_ext, data_ext, ext_ensembles, fitting_ranges.ranges_continuum_ABC, continuum_correlated, figure_root, label='%s_ext' % label)
        extra = {'continuum': continuum_ext, 'data': data_ext, 'ensembles': ext_ensembles}

        flow_correlated = False
        limits, flow_fits = extrapolate.flow_extrapolation(continuum, data, ensembles, fitting_ranges.ranges_flow, flow_correlated, figure_root, extra=extra, label=label)

        # Continuum limit without cD211.
        continuum_ABC, _ = extrapolate.continuum_extrapolation(params, data, ensembles, fitting_ranges.ranges_continuum_ABC, continuum_correlated, figure_root, label='%s_ABC' % label)
        limits_ABC, _ = extrapolate.flow_extrapolation(continuum_ABC, {e: data[e] for e in ensembles[:3]}, ensembles[:3], fitting_ranges.ranges_flow, flow_correlated, figure_root, extra=extra, label='%s_ABC' % label)
        # Pion cross-check: linear flow fit over the late window that includes the extended branch.
        limits_late, _ = extrapolate.flow_extrapolation({'pion': continuum['pion']}, data, ensembles, fitting_ranges.ranges_flow_late, flow_correlated, figure_root, extra=extra, label='%s_late' % label)

        # An operator with n indices measures <x^(n-1)> of q + (-1)^n qbar.  The s insertion in
        # K+ = u sbar sees only the sbar, so its sbar moment ratios are (-1)^n R_n (note, final results).
        charge_conjugation = {'pion': 1, 'kaon': 1, 'kaon_s': -1}
        pdf_input = {k: {moment: charge_conjugation[k] ** moment * limits[k][moment] for moment in limits[k]} for k in limits}
        # Temporarily use the pion priors for the pion and both kaon flavor insertions.
        pdf_prior = True
        pdfs = {k: reconstruction.pdf_reconstruction(k, pdf_input[k], pdf_prior, figure_root, label=label) for k in limits}

        summary[method] = {
            'continuum': {'std': continuum, 'ext': continuum_ext, 'ABC': continuum_ABC},
            'continuum_details': {'std': continuum_details, 'ext': continuum_ext_details},
            'limits': {'default': limits, 'ABC': limits_ABC, 'late': limits_late},
            'flow_fits': flow_fits,
            'pdf': pdfs,
        }

    #%%
    with open(output_root / 'extrapolation_bootstrap.pckl', 'wb') as dfile:
        pickle.dump(summary, dfile)
