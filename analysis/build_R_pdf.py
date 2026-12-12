import numpy as np
import funcs as tp


def mass_samples(params, data2, k, result):
    """Ground-state energy for every resample, from the 2pt fit if available."""
    T = params['T']
    if result is None:
        return np.asarray([tp.cal_mass(data2[k][ls].real, mtype='cosh', tau=params['tau'])[T // 2] for ls in range(params['relen'])])
    return np.asarray([result[k][ls][1] for ls in range(params['relen'])])


def build_R_pdf(params, data2, data3, metadata, result):
    """Moment ratios R_n = C3_n / (C3_2 (-m)^(n-2)) = F_n / F_2 before matching.

    R[k][moment][tau][tsep] has shape [resample, tsep + 1].  The flow key tau is the
    nominal flow index, t/t0 = tau / 10.  Matching is applied after the continuum limit.
    """
    x = {tsep: np.arange(tsep + 1) - tsep // 2 for tsep in params['tsep_list']}
    R = {}
    for k in params['key_3pt']:
        mass = mass_samples(params, data2, k, result)
        R[k] = {}
        for moment in range(3, 7):
            R[k][moment] = {}
            for iflow, tau in enumerate(metadata['tau_list']):
                R[k][moment][tau] = {}
                for tsep in params['tsep_list']:
                    numerator = np.asarray(data3['%s-PDF-n_%d' % (k, moment)][tsep][:, iflow, :]).real
                    denominator = np.asarray(data3['%s-PDF-n_2' % k][tsep][:, iflow, :]).real
                    R[k][moment][tau][tsep] = numerator / (denominator * ((-mass) ** (moment - 2))[:, None])
    return x, R
