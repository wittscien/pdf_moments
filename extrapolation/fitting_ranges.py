HADRONS = ['pion', 'kaon', 'kaon_s']
MOMENTS = range(3, 7)

# Ensembles entering the linear continuum fit in a^2/t0.
ranges_continuum = {k: {moment: ['cA211', 'cB211', 'cC211', 'cD211'] for moment in MOMENTS} for k in HADRONS}
# Same as the earlier analysis (no cD211), for comparison.
ranges_continuum_ABC = {k: {moment: ['cA211', 'cB211', 'cC211'] for moment in MOMENTS} for k in HADRONS}

# Linear flow-time fit window in t/t0 (both ends included).
ranges_flow = {k: {moment: (1.7, 2.5) for moment in MOMENTS} for k in HADRONS}

# Pion cross-check with the extended flow branch: t/t0 = 2.5 (standard, A-D continuum) and
# 2.9-3.3 (APAP+APP, A-C continuum).  With tau_cut = 1.5 sqrt(8t) and two excited states (5
# parameters without cross terms) the fits on cA211 and cB211 keep 9 points at t/t0 = 3.3, 6 at
# 3.7 and 4 at 4.1; fit_three_excited.EXT_MIN_DOF = 3 sets the same limit in main.py.
ranges_flow_late = {'pion': {moment: (2.5, 3.3) for moment in MOMENTS}}
