# Each list is [n, tmin, tmax], with both time endpoints included.
# kaon_s uses the kaon C2 on the configurations with an s-quark insertion.
ranges_two = {
    'cA211': {'pion': [1, 13, 32], 'kaon': [1, 13, 32], 'kaon_s': [1, 13, 32]},
    'cB211': {'pion': [1, 22, 48], 'kaon': [1, 22, 48], 'kaon_s': [1, 22, 48]},
    'cC211': {'pion': [1, 23, 48], 'kaon': [1, 28, 48], 'kaon_s': [1, 28, 48]},
    # cD211 stops at tmax = 48 (as B, C): the tmin scan from 2 to tmax = 64 would need the
    # covariance of 63 points from the 60 kaon configurations, which is singular.
    'cD211': {'pion': [1, 28, 48], 'kaon': [1, 34, 48], 'kaon_s': [1, 34, 48]},
}

# Each list is [n, tins].  tins maps tsep to the selected half-width of the plateau.
ranges_three = {
    'cA211': {k: [1, {24: 2, 28: 2, 32: 2}] for k in ['pion', 'kaon', 'kaon_s']},
    'cB211': {k: [1, {28: 2, 32: 2, 36: 2}] for k in ['pion', 'kaon', 'kaon_s']},
    'cC211': {k: [1, {32: 2, 40: 2, 48: 2}] for k in ['pion', 'kaon', 'kaon_s']},
    'cD211': {k: [1, {38: 2, 48: 2, 58: 2}] for k in ['pion', 'kaon', 'kaon_s']},
}
