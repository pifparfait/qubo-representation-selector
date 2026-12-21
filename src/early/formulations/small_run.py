import numpy as np, ms_core as C, lattice2 as L, big_run_lib as B, time, json, math
out = {}
for m, reads, sweeps in ((3, 200, 2000), (4, 500, 5000)):
    F = C.family(m)
    for name in ('standard', 'standard normalized', 'lattice LLL'):
        rows = []
        for seed in (1, 2, 3):
            for k, I in enumerate(F):
                t = time.time()
                if name == 'lattice LLL':
                    x0, K = L.reduce(I); tp = time.time() - t; t = time.time()
                    p, ok, nv, nq = B.solve_lat(I, x0, K, reads, sweeps, seed*1000+k)
                else:
                    tp = 0; p, ok, nv, nq = B.solve_std(I, reads, sweeps, seed*1000+k, norm=(name != 'standard'))
                tr = time.time() - t; tread = tr/reads
                tts = tp + (tread*math.log(0.01)/math.log(1-p) if 0 < p < 1 else (tread if p == 1 else math.inf))
                rows.append(dict(seed=seed, ok=ok, p=p, tts=tts, nv=nv, nq=nq))
        solved = [sum(r['ok'] for r in rows if r['seed'] == s) for s in (1, 2, 3)]
        tts = [r['tts'] for r in rows]
        res = dict(solved=solved, hit=100*np.mean([r['p'] for r in rows]), tts_med=float(np.median(tts)), nv=rows[0]['nv'], nq=float(np.mean([r['nq'] for r in rows])))
        out[f'm={m} {name}'] = res
        print(f'm={m} {name}: solved {solved} of 12, hit {res["hit"]:.2f}%, median TTS99 {res["tts_med"]:.3f}s, vars {res["nv"]}, coupl {res["nq"]:.0f}', flush=True)
json.dump(out, open('small_results.json', 'w'), indent=1, default=float)
