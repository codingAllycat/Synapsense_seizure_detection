"""Task 2: 14 window + 27 context features across 4 window groups, medians and single-feature AUC
(TC inside seizureTimes vs FA alarmed windows). Train people, OOF scores, thr 0.59."""
import numpy as np
import pandas as pd
from common import *

w = pd.read_pickle(OUT / 'win_train.pkl')
r = pd.read_pickle(OUT / 'rec_train.pkl')
feats = pd.read_pickle(PROC / 'features_all.pkl')
ctx = pd.read_pickle(PROC / 'features_ctx.pkl')
F = pd.concat([feats, ctx], axis=1)
WF, CF = list(feats.columns), list(ctx.columns)

caught = set(r.index[r.is_tc & r.hit & (r.source == 'seizure')])
w['grp'] = None
tcw = w['tc']
w.loc[tcw & w.seq.isin(caught), 'grp'] = 'TC caught (in sz)'
w.loc[tcw & ~w.seq.isin(caught), 'grp'] = 'TC missed (in sz)'
faw = w.source == 'false_alarm'
w.loc[faw & w.above, 'grp'] = 'FA p>=0.59'
w.loc[faw & ~w.above, 'grp'] = 'FA p<0.59'
g = w[w.grp.notna()].copy()
X = F.iloc[g['row'].to_numpy()].reset_index(drop=True)
X['grp'] = g['grp'].to_numpy(); X['group'] = g['group'].to_numpy()
ORDER = ['TC caught (in sz)', 'TC missed (in sz)', 'FA p>=0.59', 'FA p<0.59']

lines = []
P = lambda *a: lines.append(' '.join(str(x) for x in a))
cnt = X.groupby('grp').agg(windows=('group', 'size'), people=('group', 'nunique')).reindex(ORDER)
P('## Window groups (train)'); P(md(cnt))
share = X[X.grp.str.startswith('TC')].groupby('grp')['group'].apply(lambda s: (s == 'osdb_1643').mean()).round(3)
P('share of TC windows from osdb_1643:', share.to_dict())
share39 = X[X.grp == 'FA p>=0.59']['group'].value_counts(normalize=True).head(3).round(3).to_dict()
P('top people among FA p>=0.59 windows:', share39)


def table(X, cols):
    med = X.groupby('grp')[cols].median().reindex(ORDER).T
    tc_in = X.grp.str.startswith('TC')
    fa_al = X.grp == 'FA p>=0.59'
    fa_all = X.grp.str.startswith('FA')
    not1643 = X.group != 'osdb_1643'
    not39 = X.group != 'osdb_39'
    med['AUC TC vs FA-alarmed'] = [auc(X.loc[tc_in, c], X.loc[fa_al, c]) for c in cols]
    med['AUC excl. 1643'] = [auc(X.loc[tc_in & not1643, c], X.loc[fa_al, c]) for c in cols]
    med['AUC excl. 1643+39'] = [auc(X.loc[tc_in & not1643 & not39, c], X.loc[fa_al & not39, c]) for c in cols]
    med['AUC TC vs all FA'] = [auc(X.loc[tc_in, c], X.loc[fa_all, c]) for c in cols]
    med['AUC caught vs missed'] = [auc(X.loc[X.grp == ORDER[0], c], X.loc[X.grp == ORDER[1], c]) for c in cols]
    med['|AUC-0.5| (TC vs FA-al)'] = (med['AUC TC vs FA-alarmed'] - 0.5).abs()
    return med


P('\n## 14 window features: medians per group and single-feature AUC')
t_w = table(X, WF)
P(md(t_w.sort_values('|AUC-0.5| (TC vs FA-al)', ascending=False)))
P('\n## 27 context features')
t_c = table(X, CF)
P(md(t_c.sort_values('|AUC-0.5| (TC vs FA-al)', ascending=False)))
allt = pd.concat([t_w, t_c])
ov = allt[allt['|AUC-0.5| (TC vs FA-al)'] < 0.1].index.tolist()
P('\nFeatures with |AUC-0.5| < 0.10 for TC-in-sz vs FA-alarmed (near-complete overlap):', ov)
P('Best separating features (|AUC-0.5| top 5):',
  allt['|AUC-0.5| (TC vs FA-al)'].sort_values(ascending=False).head(5).round(3).to_dict())

# person-balanced AUC: each person's TC windows weighted equally (average of per-person AUCs vs pooled FA-alarmed)
fa_al = X[X.grp == 'FA p>=0.59']
pp = {}
for c in WF + CF:
    vals = []
    for gname, d in X[X.grp.str.startswith('TC')].groupby('group'):
        if len(d) >= 20:
            vals.append(auc(d[c], fa_al[c]))
    pp[c] = (np.nanmean(vals), np.nanmin(vals), np.nanmax(vals), len(vals))
pp = pd.DataFrame(pp, index=['mean per-person AUC', 'min', 'max', 'people']).T.sort_values('mean per-person AUC')
P('\n## Per-person AUC (each TC person with >= 20 in-sz windows vs pooled FA-alarmed windows)')
P(md(pp))
X.to_pickle(OUT / 'feat_groups.pkl')
(OUT / 't2_features.md').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
