"""Representation selector on the published data of arXiv:2612.19771 (Table I, Dominick's L=20).
Uses data/runs/dominicks_l20_cells.json from github.com/alpha7en/quantum_pricing_compilation (MIT / CC BY-NC).
Compares: (a) their fixed recommendation (Surj-Adj; Surj-Lin where it does not exist), (b) best global fixed encoding,
(c) rule learned leaving one category out (feature: K), (d) per-instance pilots (r reads per encoding,
evaluated on the other 30-r), (e) per-cell oracle."""
import json, sys, collections, numpy as np
path = sys.argv[1]
d = json.load(open(path))
cells = collections.defaultdict(dict)
for c in d['cells_l20']:
    cells[(c['category'], c['M'], c['K'])][c['encoding']] = np.array(c['runs_profit_ratio'])
keys = sorted(cells)
def paper(k):  # the paper's recommendation: surjective code
    v = cells[k]; return 'surj_adj' if 'surj_adj' in v else 'surj_lin'
def score(k, enc, idx=slice(None)): return cells[k][enc][idx].mean()
encs = sorted({e for k in keys for e in cells[k]})
res = {}
res['paper_surj'] = [score(k, paper(k)) for k in keys]
fixed = {e: np.mean([score(k, e) if e in cells[k] else score(k, paper(k)) for k in keys]) for e in encs}
bestfix = max(fixed, key=fixed.get)
res['best_fixed(' + bestfix + ')'] = [score(k, bestfix) if bestfix in cells[k] else score(k, paper(k)) for k in keys]
# learned rule: for each K, the encoding with the best mean on the OTHER categories
cats = sorted({k[0] for k in keys}); rule = []; rule_tab = {}
for k in keys:
    tr = [j for j in keys if j[0] != k[0] and j[2] == k[2]]
    cand = [e for e in cells[k] if all(e in cells[j] for j in tr)]
    e = max(cand, key=lambda e: np.mean([score(j, e) for j in tr])); rule.append(score(k, e)); rule_tab[k] = e
res['rule_K_leave1cat'] = rule
for r in (2, 3, 5):
    out = []
    for k in keys:
        e = max(cells[k], key=lambda e: cells[k][e][:r].mean())
        out.append(cells[k][e][r:].mean())
    # reference on the same evaluated reads
    res[f'pilots_r{r}'] = out
    res[f'paper_surj_eval_r{r}'] = [cells[k][paper(k)][r:].mean() for k in keys]
res['oracle'] = [max(score(k, e) for e in cells[k]) for k in keys]
Ks = np.array([k[2] for k in keys])
summary = {}
for n, v in res.items():
    v = np.array(v); summary[n] = dict(all=v.mean(), **{f'K{K}': v[Ks == K].mean() for K in sorted(set(Ks))})
print(f"{'method':28s} " + ' '.join(f'{c:>6s}' for c in summary['oracle']))
for n, s in summary.items(): print(f'{n:28s} ' + ' '.join(f'{x:6.3f}' for x in s.values()))
print('\nlearned rule by K:', sorted({(k[2], e) for k, e in rule_tab.items()}))
print('fixed global:', {e: round(v, 3) for e, v in sorted(fixed.items(), key=lambda x: -x[1])})
# paired test per cell: rule vs the paper's recommendation
from scipy.stats import wilcoxon
a, b = np.array(res['rule_K_leave1cat']), np.array(res['paper_surj'])
print('cells rule>paper:', int((a > b + 1e-12).sum()), '/', len(a), ' ties:', int((abs(a - b) < 1e-12).sum()), ' Wilcoxon p =', wilcoxon(a, b).pvalue)
json.dump(dict(summary=summary, rule={f'{k}': e for k, e in rule_tab.items()}), open(sys.argv[2], 'w'), indent=1, default=float)
