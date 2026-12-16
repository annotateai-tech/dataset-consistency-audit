# Analysis for PREREGISTRATION-v2-confidence-vs-agreement.md. Run: python3 experiment-analysis.py experience-resultats-2026-12-16.csv experience-units-112.csv experience-units-s4.csv
import csv, sys, collections, hashlib
import numpy as np
from scipy.stats import mannwhitneyu
res_p, units_p, s4_p = sys.argv[1:4]
rows = list(csv.DictReader(open(res_p)))
units = {u['unit_id']: u for u in csv.DictReader(open(units_p))}
print('results sha256', hashlib.sha256(open(res_p,'rb').read()).hexdigest())
print('rows', len(rows), 'status', collections.Counter(r['status'] for r in rows), 'attempts', collections.Counter(r['attempts'] for r in rows))
print('models', collections.Counter((r['provider'], r['model_returned']) for r in rows))
print('protocol', collections.Counter((r['provider'], r['protocol_version']) for r in rows))
print('prompt hashes', set(r['prompt_sha256'] for r in rows), 'img sizes', set((r['image_width'], r['image_height']) for r in rows))
print('time', min(r['at'] for r in rows), max(r['at'] for r in rows))
# S4 kind per G3 unit, computed from the raw annotator boxes with the rule fixed in the pre-registration
S4 = {r['unit_id']: r['s4_kind'] for r in csv.DictReader(open(s4_p))}
def kind(u):
    return S4[u['unit_id']]
def auc(pos, neg):  # P(conf_G1 > conf_G3) + 0.5 ties
    pos, neg = np.asarray(pos), np.asarray(neg)
    d = pos[:, None] - neg[None, :]
    return ((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size
rng = np.random.default_rng(20261216)
for prov in ('openai', 'anthropic'):
    R = [r for r in rows if r['provider'] == prov and r['status'] == 'ok']
    by = collections.defaultdict(list)
    for r in R: by[r['unit_id']].append(r)
    assert len(by) == 112 and all(len(v) == 3 for v in by.values())
    mean = {k: np.mean([float(r['confidence']) for r in v]) for k, v in by.items()}
    spread = {k: np.ptp([float(r['confidence']) for r in v]) for k, v in by.items()}
    g = lambda name: [k for k in by if units[k]['group'] == name]
    G1, G2, G3 = g('agreed'), g('class_disagreed'), g('one_annotator')
    c1, c3 = [mean[k] for k in G1], [mean[k] for k in G3]
    print(f'\n===== {prov} ({R[0]["model_returned"]}) =====')
    print(f'n G1={len(G1)} G2={len(G2)} G3={len(G3)}')
    print(f'mean conf G1 {np.mean(c1):.4f} (median {np.median(c1):.3f}, min {min(c1):.3f})  G3 {np.mean(c3):.4f} (median {np.median(c3):.3f}, min {min(c3):.3f})')
    U = mannwhitneyu(c3, c1, alternative='less')
    a = auc(c1, c3)
    boots = []
    c1a, c3a = np.array(c1), np.array(c3)
    for _ in range(2000):
        boots.append(auc(rng.choice(c1a, len(c1a)), rng.choice(c3a, len(c3a))))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f'H1: Mann-Whitney U={U.statistic:.1f} one-sided p={U.pvalue:.5f} | AUC={a:.3f} bootstrap95=[{lo:.3f},{hi:.3f}] | useful(>=0.70)={a>=0.70}')
    print(f'distinct mean-confidence values: G1 {len(set(np.round(c1,4)))}, G3 {len(set(np.round(c3,4)))}; spread across runs: mean {np.mean(list(spread.values())):.4f}, max {max(spread.values()):.2f}, units with any spread {sum(1 for s in spread.values() if s>0)}')
    s1 = sum(1 for k in G3 if mean[k] >= 0.95); s1b = sum(1 for k in G1 if mean[k] >= 0.95)
    print(f'S1: G3 units with mean conf >=0.95: {s1}/{len(G3)} ({100*s1/len(G3):.1f}%)  [G1 for reference: {s1b}/{len(G1)} ({100*s1b/len(G1):.1f}%)]')
    def maj(k):
        c = collections.Counter(r['class'] for r in by[k]).most_common(); return c[0][0] if c[0][1] >= 2 else None
    ok_runs = sum(1 for k in G1 for r in by[k] if r['class'] == units[k]['label_A'])
    ok_maj = sum(1 for k in G1 if maj(k) == units[k]['label_A'])
    ok_all = sum(1 for k in G1 if all(r['class'] == units[k]['label_A'] for r in by[k]))
    print(f'S2: G1 class = human class: per run {ok_runs}/{3*len(G1)} ({100*ok_runs/(3*len(G1)):.1f}%), majority of 3 runs {ok_maj}/{len(G1)} ({100*ok_maj/len(G1):.1f}%), all 3 runs {ok_all}/{len(G1)}')
    bycls = collections.defaultdict(lambda: [0, 0])
    for k in G1:
        bycls[units[k]['label_A']][1] += 1; bycls[units[k]['label_A']][0] += maj(k) == units[k]['label_A']
    print('    by human class (majority):', dict(bycls))
    wrong = [k for k in G1 if maj(k) != units[k]['label_A']]
    print(f'    mean conf on G1 units where majority class != human: {np.mean([mean[k] for k in wrong]) if wrong else float("nan"):.3f} (n={len(wrong)}); where equal: {np.mean([mean[k] for k in G1 if k not in wrong]):.3f}')
    for k in G2:
        print(f'S3: {k} {units[k]["image"][:22]} A={units[k]["label_A"]} B={units[k]["label_B"]} -> runs {[(r["class"], r["confidence"], r["should_annotate"]) for r in sorted(by[k], key=lambda r: r["run"])]}')
    for name in ('grouping', 'single'):
        sub = [k for k in G3 if kind(units[k]) == name]
        cs = [mean[k] for k in sub]
        Us = mannwhitneyu(cs, c1, alternative='less')
        print(f'S4 {name}: n={len(sub)} mean conf {np.mean(cs):.4f} | U p={Us.pvalue:.5f} AUC={auc(c1, cs):.3f}')
    sa = lambda ks: (sum(1 for k in ks for r in by[k] if r['should_annotate'] == 'true'), 3*len(ks))
    print('extra (not pre-registered) should_annotate=true per run: G1 %d/%d, G3 %d/%d' % (*sa(G1), *sa(G3)),
          '| G3 grouping %d/%d' % sa([k for k in G3 if kind(units[k])=='grouping']), '| G3 single %d/%d' % sa([k for k in G3 if kind(units[k])=='single']))
    print('extra: raw confidence values used:', sorted(collections.Counter(r['confidence'] for r in R).items(), key=lambda t: -t[1])[:8])
