from pathlib import Path
from collections import defaultdict,Counter
import csv,json
out=Path(__file__).parent
p=Path('C:/Users/LiauwTzMing/Documents/AIST4010/Project/AIST-4010-Project')
root=next((p/'kaggle_output/oos_data').rglob('Datasets/BANKING77-OOS'))
def pairs(path):
    t=(path/'seq.in').read_text(encoding='utf8').splitlines()
    l=(path/'label').read_text(encoding='utf8').splitlines()
    assert len(t)==len(l)
    return list(zip([x.strip().lower() for x in t],l))
refs=defaultdict(set)
for split in ('train','valid','test'):
    for t,l in pairs(root.parent/'BANKING77'/split):
        refs[t].add(l)
audit=Counter()
with (out/'training_label_audit.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f);w.writerow(['row','text','published_label','reference_labels','status'])
    for i,(t,l) in enumerate(pairs(root/'train')):
        labels=refs.get(t,set())
        status='unmatched' if not labels else 'ambiguous' if len(labels)>1 else 'agree' if l in labels else 'disagree'
        audit[status]+=1
        w.writerow([i,t,l,'|'.join(sorted(labels)),status])
print(audit)
for s in ('train','valid','test','id-oos/test','ood-oos/test'):
    rows=pairs(root/s); print(s,len(rows),'blank',sum(not t for t,l in rows))
(out/'audit_counts.json').write_text(json.dumps(audit,indent=2))
