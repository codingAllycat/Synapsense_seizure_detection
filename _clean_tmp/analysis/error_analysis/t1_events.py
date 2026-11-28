"""Task 1: FA recordings alarmed, TC events missed vs caught, alarm latency (train OOF, thr 0.59)."""
import numpy as np
import pandas as pd
from common import *

m = load_meta()
p = load_p()
e = prepare(m, 'train')
r, w = recordings(e, p, THR)
r.to_pickle(OUT / 'rec_train.pkl')
w[['row', 'seq', 'source', 'group', 'sub_type', 't_mid', 'label', 'sz', 'tc', 'p', 'above', 'on', 'run']].to_pickle(OUT / 'win_train.pkl')

lines = []
P = lambda *a: lines.append(' '.join(str(x) for x in a))

sz = r[(r['source'] == 'seizure') & r['is_sz']]
tc = sz[sz['is_tc']]
fa = r[r['source'] == 'false_alarm']
P('## Sanity check vs README (train OOF @ 0.59)')
P(f'TC TPR {tc["hit"].mean():.3f} ({tc["hit"].sum()}/{len(tc)}), FA alarmed {fa["alarmed"].mean():.3f} '
  f'({fa["alarmed"].sum()}/{len(fa)}), NDA alarmed {r.loc[r.source=="nda","alarmed"].mean():.3f}, '
  f'WISDM alarmed {r.loc[r.source=="wisdm","alarmed"].mean():.3f}')

# ---- (a) FA recordings alarmed ----
P('\n## 1a. FA recordings alarmed')
fa_al = fa[fa['alarmed']].sort_values('max_p', ascending=False)
per = fa.groupby('group').agg(fa_recs=('alarmed', 'size'), fa_alarmed=('alarmed', 'sum')).sort_values('fa_alarmed', ascending=False)
per['share_of_all_alarmed'] = per['fa_alarmed'] / per['fa_alarmed'].sum()
per['cum_share'] = per['share_of_all_alarmed'].cumsum()
per['rate'] = per['fa_alarmed'] / per['fa_recs']
P(f'{len(fa_al)} of {len(fa)} FA recordings alarmed, from {(per.fa_alarmed>0).sum()} of {len(per)} people with FA recordings')
P(per.head(12).round(3).pipe(md))
top_n = {k: per['share_of_all_alarmed'].head(k).sum() for k in (1, 3, 5, 10)}
P('share of alarmed FA recordings from top-k people:', {k: round(v, 3) for k, v in top_n.items()})
P('\nFA share alarmed per person (people with >= 5 FA recordings): median',
  round(per.loc[per.fa_recs >= 5, 'rate'].median(), 3))
P('\nTop 20 alarmed FA recordings by max p:')
P(fa_al.head(20)[['group', 'event_id', 'max_p', 'n_on', 'n_win', 'first_on']].round(3).pipe(md))
P('\nmax p of alarmed FA recordings: quantiles', fa_al['max_p'].quantile([0, .25, .5, .75, 1]).round(3).to_dict())
P('alarm duration (windows on, 5 s step) of alarmed FA recordings: median', fa_al['n_on'].median(),
  ' | share with only 1 on-window', round((fa_al['n_on'] == 1).mean(), 3))

# ---- (b) TC missed vs caught per person ----
P('\n## 1b. TC events caught vs missed (per person)')
pp = tc.groupby('group').agg(tc_events=('hit', 'size'), caught=('hit', 'sum'))
pp['missed'] = pp['tc_events'] - pp['caught']
pp['tpr'] = pp['caught'] / pp['tc_events']
pp = pp.sort_values('tc_events', ascending=False)
P(pp.round(3).pipe(md))
P(f'total {len(tc)} TC events, caught {tc.hit.sum()}, missed {(~tc.hit).sum()}; per-person mean TPR {pp.tpr.mean():.3f}')
x = tc[tc.group != 'osdb_1643']
P(f'excluding osdb_1643: {len(x)} TC events, TPR {x.hit.mean():.3f}')
P('\nmax p inside seizureTimes: caught median', round(tc.loc[tc.hit, 'max_p_sz'].median(), 3),
  '| missed median', round(tc.loc[~tc.hit, 'max_p_sz'].median(), 3))
mis = tc[~tc.hit]
P('missed events: max p inside seizureTimes quantiles', mis['max_p_sz'].quantile([0, .25, .5, .75, 1]).round(3).to_dict())
P(f'missed events with max p >= 0.59 somewhere inside (but < 5 s in a row): {(mis.max_p_sz >= THR).sum()}')
P(f'missed events that alarmed OUTSIDE seizureTimes (before/after): {mis.alarmed.sum()}')
tc_dur = (tc['sz_end'] - tc['sz_start'])
P('seizureTimes duration (s, from labelled window centres): caught median', round(tc_dur[tc.hit].median(), 1),
  '| missed median', round(tc_dur[~tc.hit].median(), 1))
P('missed durations:', sorted(tc_dur[~tc.hit].round(0).astype(int).tolist()))
P('caught durations:', sorted(tc_dur[tc.hit].round(0).astype(int).tolist()))

# ---- (c) latency of caught TC alarms ----
P('\n## 1c. Where in seizureTimes the caught TC alarms start')
c = tc[tc.hit].copy()
c['lat_s'] = c['first_hit'] - c['sz_start']
c['lat_frac'] = c['lat_s'] / (c['sz_end'] - c['sz_start']).clip(lower=1)
c['alarm_before_sz'] = c['first_on'] < c['sz_start']
P('latency first alarm inside seizureTimes (s from seizure start): quantiles',
  c['lat_s'].quantile([0, .1, .25, .5, .75, .9, 1]).round(1).to_dict())
P('as fraction of seizure duration: quantiles', c['lat_frac'].quantile([0, .25, .5, .75, 1]).round(2).to_dict())
P(f'caught events whose alarm was already on before seizureTimes start: {c.alarm_before_sz.sum()} / {len(c)}')
P('note: the alarm needs p >= thr for 5 s, so the minimum latency is ~5 s after p first crosses.')
P('latency per person (median s, n):')
P(c.groupby('group')['lat_s'].agg(['median', 'size']).round(1).pipe(md))
c.to_pickle(OUT / 'tc_caught.pkl')
tc.to_pickle(OUT / 'tc_events.pkl')

(OUT / 't1_events.md').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
