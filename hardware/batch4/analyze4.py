import json, math, collections
M = json.load(open('meta.json')); H = json.load(open('hw_counts4.json')); labs = [l for l in ('plain', 'ibm', 'total', 'cost', 'mixer') if l in H]
def rate(c, m):
    tot = sum(c.values()); f = m['feasible']; po = pf = sub = 0
    for k, v in c.items():
        i = int(k, 2); s = str(i)
        if s in f:
            pf += v
            if abs(f[s] - m['opt']) < 1e-9: po += v
        if m['groups'] and all(sum((i >> q) & 1 for q in g) == 1 for g in m['groups']): sub += v
    return po, pf, sub, tot
agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0]))
for n in sorted(M):
    for l in labs:
        r = rate(H[l]['counts'][n], M[n]); a = agg[n.rsplit('_s', 1)[0]][l]
        for j in range(4): a[j] += r[j]
print('case config P_opt [CI95] | feasible [CI95] | subspace (XY)')
for k, d in agg.items():
    for l in labs:
        po, pf, sub, tot = d[l]
        ci = lambda x: 1.96 * math.sqrt(x / tot * (1 - x / tot) / tot)
        print(k, l, '%.4f±%.4f | %.4f±%.4f | %.4f' % (po / tot, ci(po), pf / tot, ci(pf), sub / tot))
print('jobs', {l: H[l]['job_id'] for l in labs}, 'cz', H['twoq'])
