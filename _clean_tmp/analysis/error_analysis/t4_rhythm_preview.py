"""Task 4: causal 30 s / 60 s 'evolution' features per window (train people, seizure + FA recordings).
For each window, only the signal up to the window END (t_mid + 5 s) and back L seconds is used.
 (i)   slope of dominant frequency and of spectral centroid vs time (Hz per 10 s): linear fit over the
       10 s windows on a 5 s grid inside the past L s (features_all values)
 (ii)  CV of inter-peak intervals of a_hp band-passed 1-8 Hz (causal), peaks with prominence
       >= 0.25 x the 90th percentile prominence in the span (adaptive), min distance 3 samples
 (iii) amplitude envelope trend: slope of log10(window std) vs time (per 10 s), 5 s grid
 (iv)  extra, from the plots: envelope CV and pause share over 1 s blocks (block std < 0.25 x median block std)
Each run (continuous data) is processed alone; spans need >= 15 s of history, else NaN.
"""
import time
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, find_peaks
from common import *

X = np.load(PROC / 'X_all.npy', mmap_mode='r')
w = pd.read_pickle(OUT / 'win_train.pkl')
w = w[w.source.isin(['seizure', 'false_alarm'])].sort_values(['seq', 't_mid']).reset_index(drop=True)
feats = pd.read_pickle(PROC / 'features_all.pkl')[['dom_freq', 'centroid', 'std']]
sos = butter(2, [1.0, 8.0], btype='bandpass', fs=FS, output='sos')
LS = [30, 60]
names = [f'{k}{L}' for L in LS for k in ('domf_slope', 'cent_slope', 'ipi_cv', 'env_slope', 'env_cv', 'pause_share')]
res = np.full((len(w), len(names)), np.nan, np.float32)


def slope(t, y):
    t = t - t.mean()
    d = (t * t).sum()
    return (t * (y - y.mean())).sum() / d if d > 0 else np.nan


t0 = time.time()
row_all = w['row'].to_numpy(); tm_all = w['t_mid'].to_numpy()
F = feats.to_numpy()
for run_id, idx in w.groupby('run').indices.items():
    idx = np.sort(idx)
    rows = row_all[idx]; tm = tm_all[idx]
    step = STEP[w.source.iat[idx[0]]]
    k = int(round(5 / step))                                 # stride to a 5 s grid
    x, off = stitch(X, rows, step)
    ts = tm[0] + off + np.arange(len(x)) / FS                # sample times
    xb = sosfilt(sos, x)                                     # causal band 1-8 Hz over the run
    pk, prop = find_peaks(xb, distance=3, prominence=0.005)
    pt, pp = ts[pk], prop['prominences']
    nb = len(xb) // int(FS)
    bstd = xb[:nb * int(FS)].reshape(nb, int(FS)).std(axis=1)  # 1 s block std
    bt = ts[0] + (np.arange(nb) + 1)                          # block end time
    fr = F[rows]
    for j in range(len(idx)):
        te = tm[j] + 5.0
        hist = te - ts[0]
        for li, L in enumerate(LS):
            if hist < 15:
                continue
            c = li * 6
            # (i), (iii): 5 s grid of windows whose END lies in (te - L, te]
            g = np.arange(j, -1, -k)
            g = g[tm[g] + 5.0 > te - L]
            if len(g) >= 3:
                tt = tm[g]
                res[idx[j], c + 0] = slope(tt, fr[g, 0]) * 10
                res[idx[j], c + 1] = slope(tt, fr[g, 1]) * 10
                res[idx[j], c + 3] = slope(tt, np.log10(fr[g, 2] + 1e-4)) * 10
            # (ii) inter-peak interval CV
            a, b = np.searchsorted(pt, [te - L, te], side='right')
            if b - a >= 6:
                prom = pp[a:b]
                keep = prom >= 0.25 * np.percentile(prom, 90)
                ptk = pt[a:b][keep]
                if len(ptk) >= 5:
                    ipi = np.diff(ptk)
                    res[idx[j], c + 2] = ipi.std() / ipi.mean()
            # (iv) envelope CV and pause share on 1 s blocks
            a, b = np.searchsorted(bt, [te - L, te], side='right')
            if b - a >= 10:
                s = bstd[a:b]
                med = np.median(s)
                res[idx[j], c + 4] = s.std() / (s.mean() + 1e-9)
                res[idx[j], c + 5] = (s < 0.25 * med).mean() if med > 0 else np.nan
print(f'computed in {time.time() - t0:.0f} s')
R = pd.DataFrame(res, columns=names)
R = pd.concat([w[['row', 'seq', 'source', 'group', 't_mid', 'sz', 'tc', 'p', 'above', 'on']].reset_index(drop=True), R], axis=1)
R.to_pickle(OUT / 'rhythm_feats.pkl')

rec = pd.read_pickle(OUT / 'rec_train.pkl')
caught = set(rec.index[rec.is_tc & rec.hit & (rec.source == 'seizure')])
tc = R.tc
fa = R.source == 'false_alarm'
fa_al = fa & R.above
not1643 = R.group != 'osdb_1643'
not39 = R.group != 'osdb_39'
rows_ = []
for c in names:
    rows_.append({'feature': c,
                  'med TC in sz': R.loc[tc, c].median(), 'med FA p>=thr': R.loc[fa_al, c].median(),
                  'med FA all': R.loc[fa, c].median(),
                  'AUC TC vs FA-alarmed': auc(R.loc[tc, c], R.loc[fa_al, c]),
                  'AUC TC vs all FA': auc(R.loc[tc, c], R.loc[fa, c]),
                  'excl 1643: vs FA-al': auc(R.loc[tc & not1643, c], R.loc[fa_al, c]),
                  'excl 1643: vs all FA': auc(R.loc[tc & not1643, c], R.loc[fa, c]),
                  'excl 1643+39: vs FA-al': auc(R.loc[tc & not1643 & not39, c], R.loc[fa_al & not39, c]),
                  'TC p>=thr vs FA p>=thr': auc(R.loc[tc & R.above, c], R.loc[fa_al, c]),
                  'missed-TC vs FA-al': auc(R.loc[tc & ~R.seq.isin(caught), c], R.loc[fa_al, c]),
                  'coverage TC': R.loc[tc, c].notna().mean()})
T = pd.DataFrame(rows_).set_index('feature')
T['|AUC-0.5| vs FA-al'] = (T['AUC TC vs FA-alarmed'] - 0.5).abs()

# per-person AUC: each TC person (>= 20 in-sz windows) vs pooled FA-alarmed windows
pp = {}
for c in names:
    v = [auc(d[c], R.loc[fa_al, c]) for _, d in R[tc].groupby('group') if d[c].notna().sum() >= 20]
    pp[c] = {'per-person mean AUC': np.nanmean(v), 'min': np.nanmin(v), 'max': np.nanmax(v), 'n people': len(v)}
PP = pd.DataFrame(pp).T

# reference: the same AUCs for the best existing features and for p itself
F2 = pd.concat([pd.read_pickle(PROC / 'features_all.pkl'), pd.read_pickle(PROC / 'features_ctx.pkl')], axis=1)
ref = []
for c in ['jerk_std', 'p_3_8', 'p_3_8_max30', 'acf_peak', 'strong_share60', 'p']:
    v = R['p'] if c == 'p' else pd.Series(F2[c].to_numpy()[R['row'].to_numpy()])
    ref.append({'feature': c, 'AUC TC vs FA-alarmed': auc(v[tc], v[fa_al]), 'AUC TC vs all FA': auc(v[tc], v[fa]),
                'excl 1643: vs FA-al': auc(v[tc & not1643], v[fa_al]), 'excl 1643: vs all FA': auc(v[tc & not1643], v[fa]),
                'TC p>=thr vs FA p>=thr': auc(v[tc & R.above], v[fa_al])})
REF = pd.DataFrame(ref).set_index('feature')

cnt = (f'windows: TC in sz {int(tc.sum())} ({int((tc & not1643).sum())} excl. 1643), FA all {int(fa.sum())}, '
       f'FA p>=thr {int(fa_al.sum())}, TC in sz with p>=thr {int((tc & R.above).sum())}')
txt = ('## Causal rhythm / evolution features, train people\n' + cnt + '\n\n' +
       md(T.sort_values('|AUC-0.5| vs FA-al', ascending=False)) +
       '\n\n## Per-person AUC (TC person vs pooled FA-alarmed)\n' + md(PP) +
       '\n\n## Reference: existing features and p, same window sets\n' + md(REF))
(OUT / 't4_rhythm_preview.md').write_text(txt, encoding='utf-8')
print(txt)
