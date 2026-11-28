"""Side check: the 5 s alarm rule means 6 consecutive windows >= thr on 1 s-step seizure recordings,
but only 2 consecutive windows on 5 s-step FA recordings. How would TC TPR change if seizures were also
scored on a 5 s grid (same as FA)? Each of the 5 phases is scored separately."""
import numpy as np
import pandas as pd
import common
from common import *

m = load_meta()
p = load_p()
e = prepare(m, 'train')
sz_rec = e['source'] == 'seizure'
res = []
for ph in range(5):
    keep = ~sz_rec | (np.round(e['t_mid']).astype(int) % 5 == ph)
    e2 = e[keep.to_numpy()].reset_index(drop=True).copy()
    step = e2['source'].map({**STEP, 'seizure': 5.0}).to_numpy()
    t = e2['t_mid'].to_numpy()
    e2['brk'] = (e2['seq'] != e2['seq'].shift()).to_numpy() | (np.diff(t, prepend=np.nan) > step + 0.5)
    r, _ = recordings(e2, p, THR)
    tc = r[(r.source == 'seizure') & r.is_sz & r.is_tc]
    res.append({'phase': ph, 'TC TPR (5 s grid)': tc.hit.mean(), 'caught': int(tc.hit.sum()), 'n': len(tc),
                'TPR excl. osdb_1643': tc[tc.group != 'osdb_1643'].hit.mean()})
res = pd.DataFrame(res)
r1, _ = recordings(e, p, THR)
tc1 = r1[(r1.source == 'seizure') & r1.is_sz & r1.is_tc]
txt = (f'TC TPR with 1 s grid (as in 04): {tc1.hit.mean():.3f} ({tc1.hit.sum()}/{len(tc1)}), '
       f'excl. osdb_1643 {tc1[tc1.group != "osdb_1643"].hit.mean():.3f}\n' + md(res))
(OUT / 't1b_step_check.md').write_text(txt, encoding='utf-8')
print(txt)
