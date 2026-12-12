"""Read the ETMC traceless-operator handoff in ``data/traceless_operators``.

Layout (see ``data/traceless_operators/README.md``)::

    <meson>/<sub-ensemble>/twop/<P>_<cfg>_st<st>_APAP_<meson>.h5           standard C2
    <meson>/<sub-ensemble>/twop/<P>_<cfg>_dt<dt>_st<st>_<BC>_pion.h5       B/C extended-flow C2
    <meson>/<sub-ensemble>/APAP/<P>_<cfg>_tau00-25_<label>.h5             standard C3, 0-2.5 t0
    pion/cA211a.30.32/{APAP,APP}/Aa_<cfg>_tau26-50_pion.h5                 Aa extended C3, 2.6-5.0 t0
    pion/<B,C sub>/{APAP,APP}/<P>_<cfg>_dt<dt>_tau25-50_pion.h5           B/C extended C3

``<P>`` is the two-letter tag of the sub-ensemble (``Aa`` for cA211a.30.32, ...).
Equal configuration numbers in the a and b streams are different configurations.

Two flow branches are supported:

``std``  All hadrons, APAP spectator, flow index 0..25 (t/t0 = 0.0..2.5).
``ext``  Pion only, flow index 25..50, half-sum (APAP + APP)/2 on matched
         (configuration, tsep, source) samples.  Inside the source-sink interval
         the two boundary conditions need no sign alignment; the half-sum cancels
         the terms in which the spectator crosses the temporal boundary.

Every hadron keeps its own configuration list.  The 2pt and 3pt data of one
hadron are averaged over the same sources and stay paired configuration by
configuration.

Returned data::

    data2[hadron]                   -> [configuration, time]                (complex)
    data3['<hadron>-PDF-n_<n>'][dt] -> [configuration, flow, insertion time] (real, 0..dt)
    metadata['tau_list']            -> nominal flow indices, t/t0 = index / 10
"""

from multiprocessing import Pool
from pathlib import Path
import os
import re

import h5py as h5
import numpy as np

import funcs as tp


ROOT = Path('../data/traceless_operators')

OPERATORS = {1: 'O4', 2: 'O44', 3: 'O444', 4: 'O4444', 5: 'O44444', 6: 'O444444'}
MOMENTS = tuple(OPERATORS)

# C3 label in the file name and the meson whose C2 is used.
HADRONS = {
    'pion': {'meson': 'pion', 'c3': 'pion', 'c2': 'pion'},
    'kaon': {'meson': 'kaon', 'c3': 'kaon_uins', 'c2': 'kaon'},
    'kaon_s': {'meson': 'kaon', 'c3': 'kaon_sins', 'c2': 'kaon'},
}

STD_TAUS = list(range(26))


def tag(sub):
    """'cA211a.30.32' -> 'Aa'."""
    return sub[1] + sub[5]


def sub_ensembles(ensemble, meson):
    return sorted(path.name for path in (ROOT / meson).glob('%s*' % ensemble) if path.is_dir())


def read_c2(path):
    with h5.File(path, 'r') as two_file:
        group = next(iter(two_file.keys()))
        raw = two_file['%s/mesons/twop_meson' % group][:]
    # Axes: [time, momentum, channel, real/imag].  Momentum 0 and channel 0 select the pseudoscalar.
    return raw[:, 0, 0, 0].astype(float) + 1j * raw[:, 0, 0, 1].astype(float)


def read_c3(three_file, dt, sources, taus):
    """Source-averaged C3 for all moments: {moment: [flow, 0..dt]}."""
    result = {}
    for moment, operator in OPERATORS.items():
        values = np.zeros((len(taus), dt + 1))
        for source in sources:
            group = three_file['%s/dt%d/%s' % (operator, dt, source)]
            values += np.asarray([group['tau%02d' % tau][:dt + 1] for tau in taus], dtype=float)
        result[moment] = values / len(sources)
    return result


# ----------------------------------------------------------------------------
# Discovery: one record per configuration with everything the worker must read.
# ----------------------------------------------------------------------------

def discover_std(ensemble, hadron, dt_list):
    spec = HADRONS[hadron]
    records = []
    for sub in sub_ensembles(ensemble, spec['meson']):
        folder = ROOT / spec['meson'] / sub
        pattern = re.compile(r'%s_(\d{4})_tau00-25_%s\.h5$' % (tag(sub), spec['c3']))
        for path in sorted((folder / 'APAP').glob('*_tau00-25_%s.h5' % spec['c3'])):
            match = pattern.match(path.name)
            if match is None:
                continue
            conf = int(match.group(1))
            records.append({
                'branch': 'std',
                'sub': sub,
                'conf': conf,
                'c3': {'APAP': path},
                'c2_dir': folder / 'twop',
                'c2_meson': spec['c2'],
                'dt_list': dt_list,
            })
    return records


def discover_ext(ensemble, dt_list):
    """Pion extended flow; keep configurations with every tsep in both APAP and APP."""
    records = []
    for sub in sub_ensembles(ensemble, 'pion'):
        folder = ROOT / 'pion' / sub
        prefix = tag(sub)
        if sub.startswith('cA211a'):
            # One file per configuration with all tsep; C2 is the historical APAP C2.
            for path in sorted((folder / 'APAP').glob('%s_*_tau26-50_pion.h5' % prefix)):
                conf = int(path.name.split('_')[1])
                partner = folder / 'APP' / path.name
                if not partner.exists():
                    continue
                records.append({
                    'branch': 'ext_A',
                    'sub': sub,
                    'conf': conf,
                    'c3': {'APAP': path, 'APP': partner},
                    'c2_dir': folder / 'twop',
                    'c2_meson': 'pion',
                    'dt_list': dt_list,
                })
        else:
            files = {}
            for bc in ['APAP', 'APP']:
                for path in (folder / bc).glob('%s_*_dt*_tau25-50_pion.h5' % prefix):
                    match = re.match(r'%s_(\d{4})_dt(\d+)_tau25-50_pion\.h5$' % prefix, path.name)
                    conf, dt = int(match.group(1)), int(match.group(2))
                    if conf not in files:
                        files[conf] = {}
                    if dt not in files[conf]:
                        files[conf][dt] = {}
                    files[conf][dt][bc] = path
            for conf in sorted(files):
                if all(dt in files[conf] and len(files[conf][dt]) == 2 for dt in dt_list):
                    records.append({
                        'branch': 'ext_BC',
                        'sub': sub,
                        'conf': conf,
                        'c3': {dt: files[conf][dt] for dt in dt_list},
                        'c2_dir': folder / 'twop',
                        'c2_meson': 'pion',
                        'dt_list': dt_list,
                    })
    return records


# ----------------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------------

def c2_std_path(record, source_time):
    return record['c2_dir'] / ('%s_%04d_st%02d_APAP_%s.h5' % (tag(record['sub']), record['conf'], source_time, record['c2_meson']))


def read_record_std(record):
    dt_list = record['dt_list']
    with h5.File(record['c3']['APAP'], 'r') as three_file:
        taus = [int(value) for value in three_file.attrs['tau_list']]
        assert taus == STD_TAUS, record
        # Use only sources shared by all tsep, and average the C2 over the same sources.
        sources = set(three_file['O4/dt%d' % dt_list[0]].keys())
        for dt in dt_list[1:]:
            sources &= set(three_file['O4/dt%d' % dt].keys())
        sources = sorted(sources)
        c3 = {dt: read_c3(three_file, dt, sources, taus) for dt in dt_list}
        attrs = {'flow_dt': float(three_file.attrs['flow_dt']), 't0': float(three_file.attrs['t0'])}
    c2 = np.mean([read_c2(c2_std_path(record, int(source[2:]))) for source in sources], axis=0)
    return {'c2': c2, 'c3': c3, 'taus': taus, 'nsrc': len(sources), 'attrs': attrs}


def half_sum(apap_file, app_file, dt, taus):
    sources = sorted(set(apap_file['O4/dt%d' % dt].keys()) & set(app_file['O4/dt%d' % dt].keys()))
    apap = read_c3(apap_file, dt, sources, taus)
    app = read_c3(app_file, dt, sources, taus)
    return {moment: (apap[moment] + app[moment]) / 2 for moment in MOMENTS}, sources


def read_record_ext_A(record):
    dt_list = record['dt_list']
    with h5.File(record['c3']['APAP'], 'r') as apap_file, h5.File(record['c3']['APP'], 'r') as app_file:
        taus = [int(value) for value in apap_file.attrs['tau_list']]
        assert taus == [int(value) for value in app_file.attrs['tau_list']]
        c3 = {}
        all_sources = set()
        for dt in dt_list:
            c3[dt], sources = half_sum(apap_file, app_file, dt, taus)
            all_sources |= set(sources)
        attrs = {'flow_dt': float(apap_file.attrs['flow_dt']), 't0': float(apap_file.attrs['t0'])}
    all_sources = sorted(all_sources)
    c2 = np.mean([read_c2(c2_std_path(record, int(source[2:]))) for source in all_sources], axis=0)
    return {'c2': c2, 'c3': c3, 'taus': taus, 'nsrc': len(all_sources), 'attrs': attrs}


def read_record_ext_BC(record):
    c3 = {}
    c2_list = []
    taus = None
    attrs = None
    for dt in record['dt_list']:
        with h5.File(record['c3'][dt]['APAP'], 'r') as apap_file, h5.File(record['c3'][dt]['APP'], 'r') as app_file:
            taus_dt = [int(value) for value in apap_file.attrs['flow_tau_list']]
            assert taus_dt == [int(value) for value in app_file.attrs['flow_tau_list']]
            assert np.allclose(apap_file.attrs['flow_t0_list'], np.asarray(taus_dt) / 10)
            taus = taus_dt if taus is None else taus
            assert taus == taus_dt, record
            c3[dt], sources = half_sum(apap_file, app_file, dt, taus)
            attrs = {'t0_over_a2': float(apap_file.attrs['t0'])}
        # The C2 saved by the APAP and APP jobs is the same APAP measurement; use the APAP job file.
        for source in sources:
            c2_list.append(read_c2(record['c2_dir'] / ('%s_%04d_dt%d_st%02d_APAP_pion.h5' % (
                tag(record['sub']), record['conf'], dt, int(source[2:])))))
    return {'c2': np.mean(c2_list, axis=0), 'c3': c3, 'taus': taus, 'nsrc': len(c2_list), 'attrs': attrs}


def read_record(record):
    return {'std': read_record_std, 'ext_A': read_record_ext_A, 'ext_BC': read_record_ext_BC}[record['branch']](record)


# ----------------------------------------------------------------------------
# Flow labels
# ----------------------------------------------------------------------------
# The standard files label the flow by sqrt(t0) = 0.14389 fm (flow_times = t/t0 * 0.14389), the
# extended B/C files and the cD211 kaon files by the production t0/a^2 with two or three decimals.
# A saved point at production t/a^2 = tau/10 * t0/a^2 is converted with the ensemble's t0/a^2,
# matched to the nearest integer flow index and used at t/t0 = index/10.
LABEL_SQRT_T0_FM = 0.14389


def matched_tau_list(taus, attrs, t0_over_a2):
    """Flow indices of the saved points in the ensemble's t0 convention (checks that they are unchanged)."""
    # Standard and Aa files keep the attribute as 't0', B/C extended files as 't0_over_a2'.
    [key] = [key for key in attrs if key in ('t0', 't0_over_a2')]
    for file_t0 in attrs[key]:
        if file_t0 == LABEL_SQRT_T0_FM:
            continue
        # file_t0 = t0/a^2 rounded to the stored digits.
        assert abs(file_t0 - t0_over_a2) < 0.005, (file_t0, t0_over_a2)
        matched = [int(round(tau * file_t0 / t0_over_a2)) for tau in taus]
        assert matched == list(taus), (file_t0, t0_over_a2, matched, taus)
    return list(taus)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def cache_files(params):
    corr_dir = Path('../%s/corr/%s' % (params['datadir']['mydata'], params['ensemble']))
    corr_dir.mkdir(parents=True, exist_ok=True)
    ensemble = params['ensemble']
    return (corr_dir / ('data_2pt_%s.pckl' % ensemble),
            corr_dir / ('data_3pt_%s.pckl' % ensemble),
            corr_dir / ('metadata_%s.pckl' % ensemble))


def reading(params, read2, read3):
    file_2pt, file_3pt, file_metadata = cache_files(params)

    if read2 != 'direct' and read3 != 'direct':
        data2 = tp.fast_read(file_2pt)
        data3 = tp.fast_read(file_3pt)
        metadata = tp.fast_read(file_metadata)
        for hadron in params['key_3pt']:
            metadata['tau_list'] = matched_tau_list(metadata['tau_list'], metadata['attrs'][hadron], params['t0_over_a2'])
        set_confs(params, metadata)
        return data2, data3, metadata
    assert read2 == 'direct' and read3 == 'direct', 'Read 2pt and 3pt together so that they stay paired.'

    ensemble = params['ensemble']
    dt_list = params['tsep_list']
    branch = params['flow_branch']

    data2 = {}
    data3 = {}
    metadata = {'ensemble': ensemble, 'branch': branch, 'confs': {}, 'nsrc': {}, 'attrs': {}}
    taus_all = []
    for hadron in params['key_3pt']:
        records = discover_std(ensemble, hadron, dt_list) if branch == 'std' else discover_ext(ensemble, dt_list)
        assert records, 'No %s files for %s (%s)' % (hadron, ensemble, branch)
        print('Reading %s %s (%s): %d configurations' % (ensemble, hadron, branch, len(records)), flush=True)
        with Pool(processes=os.cpu_count()) as pool:
            results = pool.map(read_record, records, chunksize=4)

        taus = results[0]['taus']
        assert all(result['taus'] == taus for result in results)
        taus_all.append(taus)
        data2[hadron] = np.asarray([result['c2'] for result in results])
        for moment in MOMENTS:
            data3['%s-PDF-n_%d' % (hadron, moment)] = {
                dt: np.asarray([result['c3'][dt][moment] for result in results]) for dt in dt_list
            }
        metadata['confs'][hadron] = [(record['sub'], record['conf']) for record in records]
        metadata['nsrc'][hadron] = np.asarray([result['nsrc'] for result in results])
        metadata['attrs'][hadron] = {key: sorted({result['attrs'][key] for result in results}) for key in results[0]['attrs']}

    assert all(taus == taus_all[0] for taus in taus_all)
    metadata['tau_list'] = taus_all[0]
    for hadron in params['key_3pt']:
        metadata['tau_list'] = matched_tau_list(metadata['tau_list'], metadata['attrs'][hadron], params['t0_over_a2'])
    metadata['t_over_t0'] = np.asarray(metadata['tau_list']) / 10
    # Old names, not used downstream: t0 stored sqrt(t0) in fm and flow_times = t/sqrt(t0) in fm.
    # metadata['t0'] = 0.14389
    # metadata['flow_times'] = metadata['t_over_t0'] * metadata['t0']

    tp.write_data(file_2pt, data2)
    tp.write_data(file_3pt, data3)
    tp.write_data(file_metadata, metadata)
    set_confs(params, metadata)
    return data2, data3, metadata


def set_confs(params, metadata):
    params['confs'] = metadata['confs']
    params['N'] = {hadron: len(confs) for hadron, confs in metadata['confs'].items()}
