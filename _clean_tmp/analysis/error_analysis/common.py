"""Shared loading + event logic for the error analysis (train people only, OOF scores).

Event logic (prepare / recordings) is copied from 04_train_evaluate.ipynb, cell TEST2,
with one addition: `window_flags` returns the per-window alarm state ('on') so that
alarm start times and alarmed windows can be inspected.
Read-only on data/processed. Never reads the OSDB 'desc' field (it is not in the processed files).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PROC = HERE.parents[2] / 'data' / 'processed'      # <repo>/data/processed
OUT = HERE
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)

ALARM_S = 5.0
STEP = {'seizure': 1.0, 'false_alarm': 5.0, 'nda': 5.0, 'wisdm': 1.0}
THR = 0.59
A_B = 0.5
KEY_B, KEY_D = 'small RF B', 'small RF D'
FS = 26.0
WIN = 260


def load_meta():
    split = pd.read_csv(PROC / 'split_by_person.csv')[['group', 'set', 'fold']]
    m = pd.read_pickle(PROC / 'meta_all.pkl').merge(split, on='group', how='left')
    return m


def load_p():
    o = pd.read_pickle(PROC / 'model_oof.pkl')
    return (A_B * o[KEY_B] + (1 - A_B) * o[KEY_D]).astype(np.float64)


def prepare(m_all, set_name='train'):
    """Same as TEST2.prepare: windows of one set, sorted in time inside each recording, run breaks."""
    e = m_all.loc[m_all['set'] == set_name, ['source', 'group', 'event_id', 'sub_type', 'activity', 't_mid', 'label']].copy()
    e['row'] = np.where((m_all['set'] == set_name).to_numpy())[0]
    w = (e['source'] == 'wisdm').to_numpy()
    e['seq'] = np.where(w, e['group'] + '_' + e['activity'].astype(str), e['source'] + '_' + e['event_id'].astype(str))
    e.loc[w, 't_mid'] = e[w].groupby('seq').cumcount().astype(float)
    e = e.sort_values(['seq', 't_mid']).reset_index(drop=True)
    t = e['t_mid'].to_numpy()
    e['brk'] = (e['seq'] != e['seq'].shift()).to_numpy() | (np.diff(t, prepend=np.nan) > e['source'].map(STEP).to_numpy() + 0.5)
    e['sz'] = (e['source'] == 'seizure').to_numpy() & (e['label'] == 1).to_numpy()
    e['tc'] = e['sz'] & (e['sub_type'] == 'Tonic-Clonic').to_numpy()
    return e


def window_flags(e, p, thr=THR):
    """Per window: p, above threshold, 'on' (alarm state after >= 5 s above thr), as in TEST2.recordings."""
    pe = p[e['row'].to_numpy()]
    t = e['t_mid'].to_numpy()
    above = pe >= thr
    start = e['brk'].to_numpy() | ~np.r_[False, above[:-1]]
    t0 = pd.Series(t).groupby(np.cumsum(start)).transform('first').to_numpy()
    on = above & (t - t0 >= ALARM_S - 1e-6)
    out = e.copy()
    out['p'] = pe
    out['above'] = above
    out['on'] = on
    out['run'] = np.cumsum(e['brk'].to_numpy())      # continuous run id (no missing data inside)
    return out


def recordings(e, p, thr=THR):
    """Same as TEST2.recordings, plus max p, alarm-start time and seizure time span."""
    w = window_flags(e, p, thr)
    w['hit'] = w['on'] & w['sz']
    w['t_on'] = np.where(w['on'], w['t_mid'], np.nan)
    w['t_hit'] = np.where(w['hit'], w['t_mid'], np.nan)
    w['t_sz'] = np.where(w['sz'], w['t_mid'], np.nan)
    w['p_sz'] = np.where(w['sz'], w['p'], np.nan)
    r = w.groupby('seq').agg(source=('source', 'first'), group=('group', 'first'), activity=('activity', 'first'),
                             event_id=('event_id', 'first'), sub_type=('sub_type', 'first'),
                             alarmed=('on', 'any'), hit=('hit', 'any'),
                             is_sz=('sz', 'any'), is_tc=('tc', 'any'), max_p=('p', 'max'), max_p_sz=('p_sz', 'max'),
                             n_win=('p', 'size'), t_first=('t_mid', 'min'), t_last=('t_mid', 'max'),
                             first_on=('t_on', 'min'), first_hit=('t_hit', 'min'),
                             sz_start=('t_sz', 'min'), sz_end=('t_sz', 'max'),
                             n_on=('on', 'sum'))
    return r, w


def auc(pos, neg):
    """AUC = P(score_pos > score_neg) (Mann-Whitney), NaNs dropped."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def stitch(X, rows, step_s):
    """Rebuild one continuous a_hp run from consecutive windows (row indices into X_all, step in s).
    Returns signal (n,) and time of sample 0 relative to the first window's t_mid (= -5 s)."""
    step = int(round(step_s * FS))
    W = np.asarray(X[rows[0], :, 0], np.float32)
    parts = [W]
    if len(rows) > 1:
        tail = np.asarray(X[rows[1:], WIN - step:, 0], np.float32)
        parts.append(tail.ravel())
    return np.concatenate(parts), -WIN / 2 / FS


def md(df, floatfmt=3):
    """DataFrame -> markdown table (no tabulate dependency)."""
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    def f(v):
        if isinstance(v, (float, np.floating)):
            return '' if not np.isfinite(v) else f'{v:.{floatfmt}f}'.rstrip('0').rstrip('.') if abs(v - round(v)) > 1e-12 else f'{int(round(v))}'
        return str(v)
    cols = [str(c) for c in df.columns]
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, row in df.iterrows():
        out.append('| ' + ' | '.join(f(v) for v in row.tolist()) + ' |')
    return '\n'.join(out)
