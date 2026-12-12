"""NNLO short-flow-time matching from ../../flowed_moments_NNLO.

The package tabulates zeta_m / zeta_n on the nominal flow grid t/t0 = index / 10
(MSbar flowed quarks, mu = 2 GeV, nf = 4, fixed-order NNLO).  The ratio
<x^(n-1)>/<x> = F_n / F_2 is matched by multiplying with zeta_2 / zeta_n.
"""

import importlib.util
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[2] / 'flowed_moments_NNLO'

_spec = importlib.util.spec_from_file_location('nnlo_match', PACKAGE / 'match.py')
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
TABLE = _module.MatchingTable(PACKAGE)


def ratio_factor(flow_index, moment, denominator):
    """Factor multiplying F_moment / F_denominator at the nominal flow index (None at zero flow)."""
    return TABLE.factor(int(flow_index), int(moment), int(denominator))
