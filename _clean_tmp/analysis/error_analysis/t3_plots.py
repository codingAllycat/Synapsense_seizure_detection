"""Task 3: signal + spectrogram (0.5-10 Hz) + p over time for top FA recordings, missed TC and caught TC.
The a_hp signal is rebuilt from the X_all windows (exactly what the model saw).
Also writes a small table of descriptors per plotted recording (t3_descriptors.md)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, butter, sosfilt, find_peaks
from common import *

X = np.load(PROC / 'X_all.npy', mmap_mode='r')
w = pd.read_pickle(OUT / 'win_train.pkl')
r = pd.read_pickle(OUT / 'rec_train.pkl')
sos_18 = butter(2, [1.0, 8.0], btype='bandpass', fs=FS, output='sos')


def rebuild(seq):
    """List of (t, x) continuous runs of one recording; t in s relative to event time."""
    d = w[w.seq == seq].sort_values('t_mid')
    step = STEP[d.source.iloc[0]]
    out = []
    for _, dr in d.groupby('run'):
        x, t0 = stitch(X, dr['row'].to_numpy(), step)
        t = dr['t_mid'].iloc[0] + t0 + np.arange(len(x)) / FS
        out.append((t, x))
    return out, d


def descriptors(runs, t_lo, t_hi):
    """Within [t_lo, t_hi]: dominant freq per 5 s block (start/end/slope), IPI CV of 1-8 Hz peaks, envelope trend."""
    tt = np.concatenate([t for t, _ in runs]); xx = np.concatenate([x for _, x in runs])
    k = (tt >= t_lo) & (tt <= t_hi)
    t, x = tt[k], xx[k]
    if len(x) < 5 * FS * 2:
        return {}
    xb = sosfilt(sos_18, x)
    nb = int(len(x) // (5 * FS))
    dom, env, tb = [], [], []
    for b in range(nb):
        s = xb[int(b * 5 * FS):int((b + 1) * 5 * FS)]
        f = np.fft.rfftfreq(len(s) * 2, 1 / FS); pw = np.abs(np.fft.rfft(s * np.hanning(len(s)), len(s) * 2)) ** 2
        band = (f >= 0.5) & (f <= 10)
        dom.append(f[band][pw[band].argmax()]); env.append(s.std()); tb.append(t[int(b * 5 * FS)])
    dom, env, tb = map(np.asarray, (dom, env, tb))
    pk, _ = find_peaks(xb, distance=3, prominence=max(0.02, 0.5 * xb.std()))
    ipi = np.diff(pk) / FS
    return {'dur_s': round(t_hi - t_lo), 'dom_f_first': dom[:2].mean(), 'dom_f_last': dom[-2:].mean(),
            'dom_f_slope_hz_per_10s': np.polyfit(tb, dom, 1)[0] * 10 if len(tb) > 2 else np.nan,
            'dom_f_iqr': np.subtract(*np.percentile(dom, [75, 25])),
            'ipi_cv': ipi.std() / ipi.mean() if len(ipi) > 3 else np.nan,
            'peak_rate_hz': len(pk) / (len(x) / FS),
            'env_std_g': env.mean(), 'env_cv': env.std() / env.mean(),
            'env_slope_per_10s_rel': np.polyfit(tb, env, 1)[0] * 10 / env.mean() if len(tb) > 2 else np.nan,
            'quiet_share': (env < 0.3 * np.median(env)).mean()}


def plot(seq, title, path):
    runs, d = rebuild(seq)
    rec = r.loc[seq]
    fig, ax = plt.subplots(3, 1, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [1.2, 1.4, 1]})
    for t, x in runs:
        ax[0].plot(t, x, lw=0.4, color='k')
        if len(x) >= 128:
            f, ts, S = spectrogram(x, fs=FS, nperseg=128, noverlap=112, nfft=256)
            band = (f >= 0.5) & (f <= 10)
            ax[1].pcolormesh(t[0] + ts, f[band], 10 * np.log10(S[band] + 1e-10), shading='auto', cmap='magma',
                             vmin=-60, vmax=-10)
    ax[2].plot(d.t_mid, d.p, '.-', ms=2, lw=0.8)
    ax[2].axhline(THR, color='r', ls='--', lw=0.8)
    on = d[d.on]
    ax[2].plot(on.t_mid, np.full(len(on), 1.02), 'r|', ms=8, label='alarm on')
    if rec.is_sz:
        for a in ax:
            a.axvspan(rec.sz_start, rec.sz_end, color='tab:blue', alpha=0.12)
    ax[0].set_ylabel('a_hp (g)'); ax[1].set_ylabel('Hz'); ax[2].set_ylabel('p'); ax[2].set_ylim(0, 1.05)
    ax[2].set_xlabel('time from event time (s); blue = seizureTimes')
    ax[0].set_title(title, fontsize=10)
    plt.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)
    if rec.is_sz:
        lo, hi = rec.sz_start - 5, rec.sz_end + 5
    else:                                   # FA: the stretch around the windows with p >= thr
        a = d[d.above]
        lo, hi = a.t_mid.min() - 5, a.t_mid.max() + 5
        lo, hi = min(lo, hi - 30), max(hi, lo + 30)
    return descriptors(runs, lo, hi)


fa = r[(r.source == 'false_alarm') & r.alarmed].sort_values('max_p', ascending=False)
fa_pick = fa.drop_duplicates('group').head(8)                 # one recording per person (FA dominated by few people)
tc = r[(r.source == 'seizure') & r.is_tc & r.is_sz]
mis = tc[~tc.hit].sort_values('max_p_sz', ascending=False)
mis_pick = mis.drop_duplicates('group').head(8)
if len(mis_pick) < 8:
    mis_pick = pd.concat([mis_pick, mis.drop(mis_pick.index).head(8 - len(mis_pick))])
cau = tc[tc.hit].copy()
cau['dur'] = cau.sz_end - cau.sz_start
cau_pick = cau.sort_values('dur').drop_duplicates('group').head(8)
if len(cau_pick) < 8:
    cau_pick = pd.concat([cau_pick, cau.drop(cau_pick.index).head(8 - len(cau_pick))])

rows = []
for kind, pick in [('FA', fa_pick), ('TCmissed', mis_pick), ('TCcaught', cau_pick)]:
    for i, (seq, rec) in enumerate(pick.iterrows()):
        fn = FIG / f'{kind}_{i + 1:02d}_{rec.group}_{rec.event_id}.png'
        ttl = (f'{kind} | {rec.group} | event {rec.event_id} | max p {rec.max_p:.2f}' +
               (f' | sz {rec.sz_start:.0f}..{rec.sz_end:.0f} s, max p in sz {rec.max_p_sz:.2f}' if rec.is_sz else ''))
        dsc = plot(seq, ttl, fn)
        rows.append({'kind': kind, 'file': fn.name, 'group': rec.group, 'max_p': rec.max_p,
                     'max_p_sz': rec.max_p_sz, **dsc})
        print(fn.name)
desc = pd.DataFrame(rows)
desc.to_pickle(OUT / 't3_descriptors.pkl')
summ = desc.groupby('kind')[[c for c in desc.columns if c not in ('kind', 'file', 'group')]].median()
(OUT / 't3_descriptors.md').write_text('## Per plotted recording\n' + md(desc.drop(columns=['max_p_sz'])) +
                                       '\n\n## Median per kind\n' + md(summ), encoding='utf-8')
print(md(desc.drop(columns=['max_p_sz']))); print(md(summ))
