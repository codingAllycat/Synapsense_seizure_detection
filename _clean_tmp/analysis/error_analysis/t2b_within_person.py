"""Task 2 add-on: caught vs missed TC windows inside the two big TC people (osdb_1643, osdb_39),
and TC (in sz) vs FA-alarmed windows of the same person osdb_39 (has both)."""
import pandas as pd
from common import *
X = pd.read_pickle(OUT / 'feat_groups.pkl')
cols = ['std', 'jerk_std', 'max_abs', 'p_0_3', 'p_3_8', 'dom_freq', 'centroid', 'acf_peak', 'zero_cross',
        'p_3_8_mean30', 'dom_freq_mean30', 'std_max30', 'strong_share30']
lines = []
for g in ['osdb_1643', 'osdb_39']:
    d = X[X.group == g]
    t = d.groupby('grp')[cols].median().T
    t['AUC caught vs missed'] = [auc(d.loc[d.grp == 'TC caught (in sz)', c], d.loc[d.grp == 'TC missed (in sz)', c]) for c in cols]
    if (d.grp == 'FA p>=0.59').any():
        t['AUC TC vs own FA-alarmed'] = [auc(d.loc[d.grp.str.startswith('TC'), c], d.loc[d.grp == 'FA p>=0.59', c]) for c in cols]
    lines += [f'## {g}: windows per group ' + str(d.grp.value_counts().to_dict()), md(t), '']
(OUT / 't2b_within_person.md').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
