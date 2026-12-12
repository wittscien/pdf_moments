from pathlib import Path
import pickle

import h5py as h5
import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt


# ETMC data are stored in data/traceless_operators/<meson>/<sub-ensemble>/.
ETMC_ENSEMBLES = ['cA211', 'cB211', 'cC211', 'cD211']
# Flow branches: 'std' is t/t0 = 0..2.5 (APAP, all hadrons); 'ext' is t/t0 = 2.5..5.0
# (pion only, half-sum of APAP and APP).
FLOW_BRANCHES = ['std', 'ext']
# sqrt(t0) of the ensembles.  With the ETMC lattice spacings below it reproduces the production
# t0/a^2 = 3.11, 4.23, 6.077 stored in the B, C, D files, and it is the value of the NNLO matching
# (../flowed_moments_NNLO/matching_settings.json).
SQRT_T0_FM = 0.1403115626156279
# SQRT_T0_FM = 0.14389  # earlier analysis: the flow label stored in the standard HDF5 files
# Lattice spacings: ETMC, arXiv:2206.15084 (PRD 107, 074506), Table VII, f_pi scale setting.


def cal_params(args):

    plt.rcParams.update({'font.size': 20})
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams['text.usetex'] = True

    params = {}
    params['tech'] = args.tech
    params['ensemble'] = args.ensemble
    etmc = params['ensemble'] in ETMC_ENSEMBLES
    read2 = args.read2
    read3 = args.read3

    params['mommax'] = 1
    params['ns_min'] = 1
    params['ns_max'] = 2

    params['tau'] = 1

    params['srcs'] = {'sp'}

    params['flow_branch'] = args.flow
    assert params['flow_branch'] in FLOW_BRANCHES
    branch_dir = {'std': 'main', 'ext': 'ext'}[params['flow_branch']]

    params['datadir'] = {}
    params['datadir']['mydata'] = 'mydata/%s' % branch_dir
    params['datadir']['2pt'] = 'data'
    params['datadir']['3pt'] = 'data'
    params['datadir']['4pt'] = 'data'
    params['figures'] = 'figures/%s' % branch_dir

    # Every 3pt hadron has its own configurations, so its 2pt data are read on the same
    # configurations; kaon_s uses the kaon C2 on the s-insertion configurations.
    if params['flow_branch'] == 'std':
        params['key_3pt'] = ['pion', 'kaon', 'kaon_s']
    else:
        params['key_3pt'] = ['pion']
    params['key_2pt'] = list(params['key_3pt'])

    if params['ensemble'] == "test":
        params['L'] = 4
        params['T'] = 8
        params['spacing'] = 0.2
        params['nsrc'] = 1
        params['nder'] = 3
        params['nflow'] = 1
        params['tsep_max_3pt'] = {'pion': 8, 'kaon': 8, 'kaon_s': 8}
        params['Z_V^l'] = 6
        params['confs'] = np.arange(1000,2020,20)
        params['confs'] = np.arange(1000,1080,20)
        params['confs'] = [0]

    elif params['ensemble'] == "C24P29":
        params['L'] = 24
        params['T'] = 72
        params['spacing'] = 0.10530
        params['nsrc'] = 2
        params['tsep_max_3pt'] = {'Sigmac': 23, 'pion': 72, 'kaon': 72, 'kaon_s': 72}
        params['tsep_max_4pt'] = {'Sigmac': 28}
        params['dt_list'] = {'Sigmac': [(1,1), (1,2), (2,1), (2,2), (2,3), (3,2), (3,3), (3,4), (4,3), (4,4), (5,5), (6,6), (7,7), (8,8), (9,9)]}
        max_dt = max(max(i, j) for (i, j) in params['dt_list']['Sigmac'])
        params['tJJ_max'] = {'Sigmac': params['tsep_max_4pt']['Sigmac'] - 2 * max_dt}
        params['Z_V^l'] = 0.79676
        params['Z_V^c'] = 1.57353
        exceptional = np.array([])
        params['confs'] = np.setdiff1d(np.arange(4050, 26550, 50),exceptional)

    elif params['ensemble'] == "C48P14":
        params['L'] = 48
        params['T'] = 96
        params['nsrc'] = 1
        params['spacing'] = 0.10530
        exceptional = np.array([])
        params['confs'] = np.setdiff1d(np.arange(2000,4640,20),exceptional)

    elif params['ensemble'] == "F32P30":
        params['L'] = 32
        params['T'] = 96
        params['nsrc'] = 1
        params['spacing'] = 0.07746
        exceptional = np.arange(10000,13000,50)
        params['confs'] = np.setdiff1d(np.arange(1000,20000,50),exceptional)
        params['confs'] = np.setdiff1d(np.arange(1000,10000,50),exceptional)

    elif params['ensemble'] == "F48P30":
        params['L'] = 48
        params['T'] = 96
        params['nsrc'] = 1
        params['spacing'] = 0.07746
        exceptional = np.array([])
        params['confs'] = np.setdiff1d(np.arange(6700,9880,20),exceptional)

    elif params['ensemble'] == "F32P21":
        params['L'] = 32
        params['T'] = 64
        params['nsrc'] = 1
        params['spacing'] = 0.07746
        exceptional = np.array([])
        params['confs'] = np.setdiff1d(np.arange(13500,36450,50),exceptional)

    elif params['ensemble'] == "F48P21":
        params['L'] = 48
        params['T'] = 96
        params['nsrc'] = 1
        params['spacing'] = 0.07746
        exceptional = np.array([5760,5780])
        params['confs'] = np.setdiff1d(np.arange(1620,6080,20),exceptional)

    elif params['ensemble'] == "H48P32":
        params['tau'] = 2
        params['L'] = 48
        params['T'] = 144
        params['nsrc'] = 1
        params['spacing'] = 0.05187
        exceptional = np.array([])
        params['confs'] = np.setdiff1d(np.arange(1000,6480,20),exceptional)

    elif params['ensemble'] == 'cA211':
        params['L'] = 32
        params['T'] = 64
        params['spacing'] = 0.09076
        # params['spacing'] = 0.0922  # earlier analysis
        params['Z_V^l'] = 1
        params['Z_V^s'] = 1
        params['tsep_list'] = [24, 28, 32]

    elif params['ensemble'] == 'cB211':
        params['L'] = 48
        params['T'] = 96
        params['spacing'] = 0.07957
        # params['spacing'] = 0.0800  # earlier analysis
        params['Z_V^l'] = 1
        params['Z_V^s'] = 1
        params['tsep_list'] = [28, 32, 36]

    elif params['ensemble'] == 'cC211':
        params['L'] = 48
        params['T'] = 96
        params['spacing'] = 0.06821
        # params['spacing'] = 0.0684  # earlier analysis
        params['Z_V^l'] = 0.73
        params['Z_V^s'] = 0.73
        params['tsep_list'] = [32, 40, 48]

    elif params['ensemble'] == 'cD211':
        params['L'] = 64
        params['T'] = 128
        params['spacing'] = 0.05692
        # params['spacing'] = 0.0569  # ETMC, PRL 134, 131902 (rounded)
        params['Z_V^l'] = 1
        params['Z_V^s'] = 1
        params['tsep_list'] = [38, 48, 58]

    if etmc:
        # Configurations are found by reading_etmc and stored in the metadata cache.
        if read2 != 'direct' and read3 != 'direct':
            metadata_file = Path('../%s/corr/%s/metadata_%s.pckl' % (
                params['datadir']['mydata'], params['ensemble'], params['ensemble']))
            with metadata_file.open('rb') as metadata_stream:
                params['confs'] = pickle.load(metadata_stream)['confs']
        else:
            params['confs'] = {}
        params['N'] = {hadron: len(confs) for hadron, confs in params['confs'].items()}
    else:
        params['N'] = len(params['confs'])

    params['hca'] = 197.3269804 / params['spacing']
    if etmc:
        # Flow time in lattice units: t/a^2 = (t/t0) * t0/a^2.
        params['t0_over_a2'] = (SQRT_T0_FM / params['spacing']) ** 2

    # No binning: every hadron is resampled over its own configurations, so that the covariance
    # of the fitted points can be estimated from N configurations (preprocess_etmc.resample_lists).
    params['bin'] = False
    # Bins per hadron, used only with params['bin'] = True.
    params['Nb'] = 60

    # Resampling setting.  The seed fixes the bootstrap samples and the prior shifts of the
    # excited-state fit (fit_three_excited.prior_shifts), which are drawn for both techniques.
    params['seed'] = ETMC_ENSEMBLES.index(params['ensemble']) if etmc else 0
    if params['tech'] == 'jackknife':
        # One jackknife length for all hadrons and ensembles (the flow and continuum fits combine
        # them sample by sample) needs the params['Nb'] bins: the hadrons have different N.
        assert params['bin'], 'jackknife needs params[\'bin\'] = True'
        params['relen'] = params['Nb'] + 1
    elif params['tech'] == 'bootstrap':
        params['boots_num'] = 200
        params['Nbs'] = params['boots_num']
        params['relen'] = params['boots_num'] + 1
    else:
        raise ValueError(params['tech'])

    return params

latcha = {'etacetac_A1_sp':r'$A_1$',
          'jpsijpsi_E_sp':r'$E$',
          'jpsijpsi_T2_sp':r'$T_2$'}

iso_dict = {'0': r'0',
            '1': r'1',
            '2': r'2',
            '1d2': r'1/2',
            '3d2': r'3/2',
            '30': r'0'}
irrep_dict = {'A1+': r'A_1^+',
            'T1-': r'T_1^-',
            'T1+': r'T_1^+',
            'T2+': r'T_2^+',
            'E+': r'E^+',
            'A1': r'A_1',
            'A2': r'A_2',
            'E2': r'E_2',
            'B1': r'B_1',
            'B2': r'B_2'}

mrkr = {0:'v', 1:'s', 2:'o', 3:'d', 4:'^', 5:'X', 6:'P'}
mrkr_offset = {1:0, 2:.1, 3:.2, 4:.3}
clrs = ['r','g','b','k','orange','DeepPink','blueviolet','RoyalBlue','MediumBlue',
        'LightPink','LavenderBlush','PaleVioletRed','HotPink','DeepPink','MediumVioletRed','Orchid','Thistle',
        'Violet','Magenta','Purple','MediumOrchid','DarkOrchid','Indigo','BlueViolet','MediumSlateBlue']
def clrscm(N,i):
    return cm.rainbow(np.linspace(0,1,N))[i]

alphas = {1:0.6, 2:.6, 3:.6, 4:.6, 5:.6, 6:.6, 7:.6}

def labels(k):
    if k == 'pion': return r'\pi'
    if k == 'kaon': return r'K'
    if k == 'kaon_s': return r'K_s'
    def label_translate(kpart):
        par_mom = kpart.split('_')
        one_label = {}
        two_label = {}

        one_label['D'] = r'D'
        one_label['Dst'] = r'D^{*}'
        one_label['Dst2'] = r'D^{*}2'
        one_label['D0st'] = r'D^{0*}'
        one_label['D0st2'] = r'D^{0*}2'
        one_label['D1'] = r'D_1'
        one_label['D12'] = r'D_12'
        one_label['1D'] = r'1D'

        one_label['Dst1D'] = r'D^{*}1D'
        one_label['D0st1D'] = r'D^{0*}1D'

        one_label['etac'] = r'\eta_c'
        one_label['jpsi'] = r'J/\psi'
        one_label['chic0'] = r'\chi_{c0}'
        one_label['chic1'] = r'\chi_{c1}'

        one_label['pion'] = r'\pi'
        one_label['rho'] = r'\rho'
        one_label['a0'] = r'a_0'
        one_label['a1'] = r'a_1'
        one_label['sigma'] = r'\sigma'

        one_label['Ds'] = r'D_s'
        one_label['Dsst'] = r'D_s^{*}'
        one_label['Ds0s'] = r'D_{s0}^{*}'
        one_label['Ds1'] = r'D_{s1}'

        one_label['eta'] = r'\eta'

        one_label['GEVPed'] = r'GEVP'
        one_label['GEVPedR'] = r'GEVPR'
        one_label['RGEVPed'] = r'RGEVP'
        one_label['Rdiag'] = r'Rdiag'

        two_label['Dpi'] = [r'D', r'\pi']
        two_label['Dstpi'] = [r'D^*', r'\pi']
        two_label['Dstpi2'] = [r'D^*2', r'\pi']

        two_label['pipi'] = [r'\pi', r'\pi']

        if len(par_mom) == 1:
            if par_mom[0] in one_label:
                return r'%s'%(one_label[par_mom[0]])
        elif len(par_mom) == 2:
            if par_mom[0] in one_label:
                return r'%s(%s)'%(one_label[par_mom[0]],par_mom[1])
        elif len(par_mom) == 3:
            if par_mom[0] in two_label:
                return r'%s(%s)%s(%s)'%(two_label[par_mom[0]][0],par_mom[1],two_label[par_mom[0]][1],par_mom[2])
        # No matching
        return par_mom

    kpart = k.split('-')

    return k
