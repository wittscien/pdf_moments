import numpy as np

import funcs as tp


def resample_lists(params):
    """{hadron: bootstrap list}.  Each hadron is resampled over its own configurations
    (params['bin'] False) or over its params['Nb'] bins; the seed is fixed per ensemble."""
    lists = {}
    for hadron, n_conf in params['N'].items():
        length = params['Nb'] if params['bin'] else n_conf
        assert n_conf >= length, 'Fewer configurations than bins for %s.' % hadron
        lists[hadron] = tp.resamplelist(length, dict(params, Mbs=length))
        assert lists[hadron].shape[0] == params['relen']
    return lists


def resample_c3(params, relist, values):
    """Real resampled C3 of one hadron: values[configuration, ...] -> [resample, ...]."""
    if params['bin']:
        values = tp.bin_data(values, params['Nb'])
    return tp.resample_general(values, params['tech'], relist).real


def preprocess(params, relists, data2, data3):
    # Binning (if params['bin']), resampling and folding of the 2pt function.
    # Each hadron has its own configurations.  Its 2pt and 3pt data share the
    # resampling list, so they stay paired.
    for k in data2.keys():
        assert len(data2[k]) == params['N'][k], 'Run ETMC 2pt with read2=direct again.'
    for k in data3.keys():
        hadron = k.split('-')[0]
        for dt in data3[k].keys():
            assert len(data3[k][dt]) == params['N'][hadron], 'Run ETMC 3pt with read3=direct again.'

    redata2 = {}
    for k in data2.keys():
        values = tp.bin_data(data2[k], params['Nb']) if params['bin'] else data2[k]
        redata2[k] = tp.resample(values, params['tech'], relists[k])

    # Fold the 2pt correlator around t=0.
    for k in redata2.keys():
        redata2[k] = (np.roll(redata2[k][:,::-1], 1, axis=1) + redata2[k]) / 2

    redata3 = {}
    for k in data3.keys():
        hadron = k.split('-')[0]
        redata3[k] = {dt: resample_c3(params, relists[hadron], data3[k][dt]) for dt in data3[k].keys()}

    return redata2, redata3
