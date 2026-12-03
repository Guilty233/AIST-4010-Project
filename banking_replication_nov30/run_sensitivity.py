from pathlib import Path
import os, sys, zipfile, csv, collections, json
root = Path(__file__).parent
project = Path('C:/Users/LiauwTzMing/Documents/AIST4010/Project/AIST-4010-Project')
os.chdir(root)
os.environ.update(MPLBACKEND='Agg', HF_HUB_OFFLINE='1', TQDM_DISABLE='1', PYTHONUTF8='1')
from tqdm.auto import tqdm
import functools
tqdm.__init__ = functools.partialmethod(tqdm.__init__, disable=True)
data = project/'kaggle_output/oos_data'
model = root/'banking77_matching_inputs_v1/minilm'
if not model.exists():
    with zipfile.ZipFile(project/'banking77_matching_inputs.zip') as z:
        for name in z.namelist():
            if name.startswith('banking77_matching_inputs_v1/minilm/'):
                z.extract(name,root)
src = (project/'kaggle_oos_experiments.py').read_text(encoding='utf-8-sig')
seed = int(sys.argv[1])
changes = {
    'SEED = 42':f'SEED = {seed}',
    'MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"':f'MODEL_NAME = {str(model)!r}',
    'RUN_DATASETS = ["clinc150", "banking77_oos"]':'RUN_DATASETS = ["banking77_oos"]',
    'RUN_METHODS = ["frozen", "finetuned", "finetuned_autoencoder"]':'RUN_METHODS = ["finetuned", "finetuned_autoencoder"]',
    'NUM_WORKERS = 2':'NUM_WORKERS = 0',
    'DATA_DIR = WORK_DIR / "oos_data"':f'DATA_DIR = Path({str(data)!r})',
    'OUTPUT_DIR = WORK_DIR / "oos_results"':f'OUTPUT_DIR = WORK_DIR / "sensitivity_{seed}"',
    '            all_results.append(result_row)':'''            groups = [("supported_test", bundle.test.texts, test_outputs, test_scores_saved, bundle.test.labels) for test_scores_saved in [test_scored[rule]]]
            groups.extend((k, bundle.oos_test[k], oos_outputs[k], scores[rule], ["oos"]*len(scores[rule])) for k,scores in oos_scored.items())
            for group, texts, outputs, scores, truth in groups:
                pd.DataFrame({"row":range(len(texts)), "text":texts, "truth":truth, "prediction":[label_names[i] for i in outputs["predictions"]], "score":scores, "threshold":threshold, "accepted":scores>=threshold}).to_csv(OUTPUT_DIR / f"{method}_{rule}_{group}.csv", index=False)
            all_results.append(result_row)''',
}
changes['    validation = read_seq_label(root / "valid")'] = """    with (Path.cwd() / 'training_label_audit.csv').open(encoding='utf8') as audit_file:
        import csv
        audited = list(csv.DictReader(audit_file))
    known = set(train.labels)
    revised = []
    for row, text, label in zip(audited, train.texts, train.labels):
        assert row['text'] == text.strip().lower() and row['published_label'] == label
        if row['status'] == 'disagree' and row['reference_labels'] not in known:
            continue
        revised.append([text, row['reference_labels'] if row['status'] == 'disagree' else label])
    assert len(revised) == 5760 and len(audited) == len(train.labels)
    train = make_split(revised)
    validation = read_seq_label(root / "valid")"""
changes['(5905, 1506, 2000)'] = '(5760, 1506, 2000)'
for old,new in changes.items():
    assert src.count(old)==1,old
    src=src.replace(old,new)
exec(compile(src,'kaggle_oos_experiments.py','exec'),globals())

