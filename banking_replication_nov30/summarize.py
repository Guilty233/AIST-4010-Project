from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.stats import binomtest
root=Path(__file__).parent
def read(p):
    with p.open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))
def write(name,rows):
    with (root/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
pairs=[]; metrics=[]
for name in ['seed_42','seed_43','seed_44','sensitivity_42']:
    folder=root/name
    rows=read(folder/'comparison_table.csv')
    assert len(rows)==4
    for row in rows:
        metrics.append(dict(run=name,**row))
    for rule in ['confidence','centroid_similarity']:
        decisions=[]
        for method in ['finetuned','finetuned_autoencoder']:
            row=next(r for r in rows if r['rejection_rule']==rule and r['method']==method)
            for group,metric,n in [('related_id_oos','far_related_id_oos',1080),('supported_test','supported_test_acceptance',2000),('unrelated_ood_oos','far_unrelated_ood_oos',1000)]:
                data=read(folder/f'{method}_{rule}_{group}.csv')
                assert len(data)==n
                accept=np.array([int(r['accepted']=='True') for r in data])
                assert np.all(accept==[float(r['score'])>=float(r['threshold']) for r in data])
                assert np.isclose(accept.mean(),float(row[metric]))
                if group=='related_id_oos': decisions.append(([(r['row'],r['text']) for r in data],accept))
        (ids,a),(ids2,b)=decisions
        assert ids==ids2
        diff=b-a
        wins=int((diff<0).sum());losses=int((diff>0).sum())
        rng=np.random.default_rng(123)
        boot=np.concatenate([rng.choice(diff,(250,len(diff))).mean(axis=1) for _ in range(40)])
        ci=np.quantile(boot,[.025,.975])*100
        pairs.append(dict(run=name,rule=rule,standard_FAR=round(a.mean()*100,3),reconstruction_FAR=round(b.mean()*100,3),difference_pp=round(diff.mean()*100,3),fixed_by_reconstruction=wins,introduced=losses,paired_ci_low=round(ci[0],3),paired_ci_high=round(ci[1],3),mcnemar_exact_p=round(binomtest(wins,wins+losses).pvalue,4) if wins+losses else 1))
write('paired_results.csv',pairs);write('all_metrics.csv',metrics)
for r in pairs: print(r)
