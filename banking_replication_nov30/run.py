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
    'OUTPUT_DIR = WORK_DIR / "oos_results"':f'OUTPUT_DIR = WORK_DIR / "seed_{seed}"',
    '            all_results.append(result_row)':'''            groups = [("supported_test", bundle.test.texts, test_outputs, test_scores_saved, bundle.test.labels) for test_scores_saved in [test_scored[rule]]]
            groups.extend((k, bundle.oos_test[k], oos_outputs[k], scores[rule], ["oos"]*len(scores[rule])) for k,scores in oos_scored.items())
            for group, texts, outputs, scores, truth in groups:
                pd.DataFrame({"row":range(len(texts)), "text":texts, "truth":truth, "prediction":[label_names[i] for i in outputs["predictions"]], "score":scores, "threshold":threshold, "accepted":scores>=threshold}).to_csv(OUTPUT_DIR / f"{method}_{rule}_{group}.csv", index=False)
            all_results.append(result_row)''',
}
for old,new in changes.items():
    assert src.count(old)==1,old
    src=src.replace(old,new)
exec(compile(src,'kaggle_oos_experiments.py','exec'),globals())
