# %% [markdown]
# # Unsupported-request detection with MiniLM
#
# This notebook implements the experiment in the proposal:
#
# 1. frozen MiniLM + a trained linear intent classifier;
# 2. jointly fine-tuned MiniLM + classifier;
# 3. jointly fine-tuned MiniLM + classifier + autoencoder reconstruction loss.
#
# Every model is evaluated with two rejection scores: maximum softmax confidence and
# cosine similarity to the nearest training-intent centroid. Thresholds are calibrated
# using **supported validation requests only** to accept at least approximately 95% of
# them. CLINC150 and BANKING77-OOS use their published splits; no OOS example is used
# for training or threshold selection.
#
# **Kaggle setup:** enable a GPU and Internet access before choosing **Run all**.

# %%
from __future__ import annotations

import gc
import json
import math
import os
import random
import urllib.request
import warnings
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

warnings.filterwarnings("ignore", message=".*GradScaler.*deprecated.*")
warnings.filterwarnings("ignore", message=".*autocast.*deprecated.*")
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# %% [markdown]
# ## 1. Experiment configuration
#
# The defaults run the complete proposal. For a short pipeline check, set
# `QUICK_RUN = True`; those subsampled results must not be used in the report.

# %%
SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RUN_DATASETS = ["clinc150", "banking77_oos"]
RUN_METHODS = ["frozen", "finetuned", "finetuned_autoencoder"]

TARGET_SUPPORTED_ACCEPTANCE = 0.95
MAX_LENGTH = 64
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 2

FINETUNE_EPOCHS = 6
FROZEN_HEAD_EPOCHS = 30
ENCODER_LR = 2e-5
HEAD_LR = 5e-4
FROZEN_HEAD_LR = 2e-3
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
AUTOENCODER_LOSS_WEIGHT = 0.10
GRADIENT_CLIP_NORM = 1.0

QUICK_RUN = False
QUICK_TRAIN_PER_INTENT = 20
QUICK_EVAL_PER_INTENT = 5
QUICK_OOS_PER_SPLIT = 300
SAVE_CHECKPOINTS = False  # True adds roughly 0.5 GB for all six models.
ERROR_EXAMPLES_PER_SETTING = 10

if Path("/kaggle/working").exists():
    WORK_DIR = Path("/kaggle/working")
else:
    WORK_DIR = Path.cwd()

DATA_DIR = WORK_DIR / "oos_data"
OUTPUT_DIR = WORK_DIR / "oos_results"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
for directory in [DATA_DIR, OUTPUT_DIR, CHECKPOINT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
print(f"Device: {DEVICE}")
if DEVICE.type != "cuda":
    print("WARNING: the full experiment is intended for a Kaggle GPU runtime.")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything()


# %% [markdown]
# ## 2. Download and validate the published dataset splits
#
# The URLs are pinned to repository commits for reproducibility. The assertions catch
# accidental schema or split changes. OOS training/validation examples distributed with
# CLINC150 and BANKING77-OOS are deliberately not returned to the training code.

# %%
CLINC_COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
BANKING_COMMIT = "fa9553312b1dba54b1be0aae2d30b13171f898e5"
CLINC_URL = (
    "https://raw.githubusercontent.com/clinc/oos-eval/"
    f"{CLINC_COMMIT}/data/data_full.json"
)
BANKING_URL = (
    "https://github.com/jianguoz/Few-Shot-Intent-Detection/archive/"
    f"{BANKING_COMMIT}.zip"
)


@dataclass
class TextSplit:
    texts: list[str]
    labels: list[str]


@dataclass
class DatasetBundle:
    name: str
    train: TextSplit
    validation: TextSplit
    test: TextSplit
    oos_test: dict[str, list[str]]


def download(url: str, destination: Path) -> Path:
    if not destination.exists():
        print(f"Downloading {destination.name} ...")
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def make_split(rows: list[list[str]]) -> TextSplit:
    return TextSplit(
        texts=[str(row[0]).strip() for row in rows],
        labels=[str(row[1]).strip() for row in rows],
    )


def read_seq_label(folder: Path) -> TextSplit:
    texts = (folder / "seq.in").read_text(encoding="utf-8").splitlines()
    labels = (folder / "label").read_text(encoding="utf-8").splitlines()
    texts = [text.strip() for text in texts]
    labels = [label.strip() for label in labels]
    if len(texts) != len(labels):
        raise ValueError(f"Mismatched text/label lengths in {folder}")
    return TextSplit(texts, labels)


def subset_per_label(split: TextSplit, limit: int) -> TextSplit:
    kept_texts, kept_labels = [], []
    counts: dict[str, int] = {}
    for text, label in zip(split.texts, split.labels):
        if counts.get(label, 0) < limit:
            kept_texts.append(text)
            kept_labels.append(label)
            counts[label] = counts.get(label, 0) + 1
    return TextSplit(kept_texts, kept_labels)


def maybe_make_quick(bundle: DatasetBundle) -> DatasetBundle:
    if not QUICK_RUN:
        return bundle
    return DatasetBundle(
        name=bundle.name,
        train=subset_per_label(bundle.train, QUICK_TRAIN_PER_INTENT),
        validation=subset_per_label(bundle.validation, QUICK_EVAL_PER_INTENT),
        test=subset_per_label(bundle.test, QUICK_EVAL_PER_INTENT),
        oos_test={
            key: values[:QUICK_OOS_PER_SPLIT] for key, values in bundle.oos_test.items()
        },
    )


def load_clinc150() -> DatasetBundle:
    path = download(CLINC_URL, DATA_DIR / f"clinc150_{CLINC_COMMIT[:8]}.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    bundle = DatasetBundle(
        name="CLINC150",
        train=make_split(raw["train"]),
        validation=make_split(raw["val"]),
        test=make_split(raw["test"]),
        oos_test={"general_oos": [str(row[0]).strip() for row in raw["oos_test"]]},
    )
    assert (len(bundle.train.texts), len(bundle.validation.texts), len(bundle.test.texts)) == (
        15000,
        3000,
        4500,
    )
    assert len(bundle.oos_test["general_oos"]) == 1000
    assert len(set(bundle.train.labels)) == 150
    return maybe_make_quick(bundle)


def load_banking77_oos() -> DatasetBundle:
    archive = download(BANKING_URL, DATA_DIR / f"banking77_oos_{BANKING_COMMIT[:8]}.zip")
    extract_dir = DATA_DIR / f"banking77_oos_{BANKING_COMMIT[:8]}"
    if not extract_dir.exists():
        print("Extracting BANKING77-OOS ...")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract_dir)
    roots = list(extract_dir.rglob("Datasets/BANKING77-OOS"))
    if len(roots) != 1:
        raise FileNotFoundError("Could not identify the BANKING77-OOS dataset root")
    root = roots[0]
    train = read_seq_label(root / "train")
    validation = read_seq_label(root / "valid")
    test = read_seq_label(root / "test")
    related = read_seq_label(root / "id-oos" / "test").texts
    unrelated = read_seq_label(root / "ood-oos" / "test").texts
    bundle = DatasetBundle(
        name="BANKING77-OOS",
        train=train,
        validation=validation,
        test=test,
        oos_test={"related_id_oos": related, "unrelated_ood_oos": unrelated},
    )
    assert (len(train.texts), len(validation.texts), len(test.texts)) == (5905, 1506, 2000)
    assert (len(related), len(unrelated)) == (1080, 1000)
    assert len(set(train.labels)) == 50
    return maybe_make_quick(bundle)


DATASET_LOADERS = {
    "clinc150": load_clinc150,
    "banking77_oos": load_banking77_oos,
}


# %% [markdown]
# ## 3. MiniLM classifier and autoencoder
#
# Mean pooling ignores padding tokens. The autoencoder follows the cited paper's joint
# training idea, with a MiniLM-sized 384→256→64→16 bottleneck and symmetric decoder.

# %%
class EncodedTextDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        tokenizer,
        labels: list[int] | None = None,
    ) -> None:
        self.encoded = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.labels = None if labels is None else torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.encoded["input_ids"].shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {key: value[index] for key, value in self.encoded.items()}
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def make_loader(
    texts: list[str],
    tokenizer,
    labels: list[int] | None = None,
    *,
    training: bool = False,
) -> DataLoader:
    dataset = EncodedTextDataset(texts, tokenizer, labels)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE if training else EVAL_BATCH_SIZE,
        shuffle=training,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )


class IntentModel(nn.Module):
    def __init__(self, model_name: str, num_labels: int, use_autoencoder: bool) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)
        self.autoencoder = None
        if use_autoencoder:
            self.autoencoder = nn.Sequential(
                nn.Linear(hidden, 256),
                nn.Tanh(),
                nn.Linear(256, 64),
                nn.Tanh(),
                nn.Linear(64, 16),
                nn.Tanh(),
                nn.Linear(16, 64),
                nn.Tanh(),
                nn.Linear(64, 256),
                nn.Tanh(),
                nn.Linear(256, hidden),
            )

    @staticmethod
    def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        embedding = self.mean_pool(output.last_hidden_state, attention_mask)
        logits = self.classifier(self.dropout(embedding))
        reconstruction = None if self.autoencoder is None else self.autoencoder(embedding)
        return embedding, reconstruction, logits


def amp_context():
    if USE_AMP:
        return torch.cuda.amp.autocast(dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def collect_outputs(
    model: IntentModel,
    texts: list[str],
    tokenizer,
) -> dict[str, np.ndarray]:
    model.eval()
    embeddings, logits = [], []
    loader = make_loader(texts, tokenizer)
    for batch in tqdm(loader, leave=False, desc="Encoding"):
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        with amp_context():
            batch_embeddings, _, batch_logits = model(input_ids, attention_mask)
        embeddings.append(batch_embeddings.float().cpu())
        logits.append(batch_logits.float().cpu())
    logits_np = torch.cat(logits).numpy()
    probabilities = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    return {
        "embeddings": torch.cat(embeddings).numpy(),
        "logits": logits_np,
        "probabilities": probabilities,
        "predictions": probabilities.argmax(axis=1),
    }


# %% [markdown]
# ## 4. Training
#
# The frozen baseline caches MiniLM embeddings and trains only the linear head. The two
# fine-tuned variants update MiniLM and use supported validation accuracy for epoch
# selection. No OOS data enters either process.

# %%
def evaluate_supported(
    model: IntentModel,
    loader: DataLoader,
    use_autoencoder: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total_count = 0.0, 0, 0
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(DEVICE, non_blocking=True)
            with amp_context():
                embedding, reconstruction, logits = model(
                    batch["input_ids"].to(DEVICE, non_blocking=True),
                    batch["attention_mask"].to(DEVICE, non_blocking=True),
                )
                ce_loss = ce_fn(logits, labels)
                if use_autoencoder:
                    rec_loss = mse_fn(reconstruction, embedding)
                    loss = (
                        (1.0 - AUTOENCODER_LOSS_WEIGHT) * ce_loss
                        + AUTOENCODER_LOSS_WEIGHT * rec_loss
                    )
                else:
                    loss = ce_loss
            count = labels.size(0)
            total_loss += loss.item() * count
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_count += count
    return total_loss / total_count, total_correct / total_count


def train_finetuned(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    tokenizer,
    num_labels: int,
    use_autoencoder: bool,
) -> tuple[IntentModel, list[dict]]:
    model = IntentModel(MODEL_NAME, num_labels, use_autoencoder).to(DEVICE)
    train_loader = make_loader(train_texts, tokenizer, train_labels, training=True)
    val_loader = make_loader(val_texts, tokenizer, val_labels)

    head_parameters = list(model.classifier.parameters())
    if model.autoencoder is not None:
        head_parameters += list(model.autoencoder.parameters())
    optimizer = AdamW(
        [
            {"params": model.encoder.parameters(), "lr": ENCODER_LR},
            {"params": head_parameters, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    steps = FINETUNE_EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=round(WARMUP_RATIO * steps),
        num_training_steps=steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    ce_fn, mse_fn = nn.CrossEntropyLoss(), nn.MSELoss()
    best_state, best_key = None, (-math.inf, math.inf)
    history = []

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        running_loss, seen = 0.0, 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{FINETUNE_EPOCHS}", leave=False)
        for batch in progress:
            labels = batch["labels"].to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_context():
                embedding, reconstruction, logits = model(
                    batch["input_ids"].to(DEVICE, non_blocking=True),
                    batch["attention_mask"].to(DEVICE, non_blocking=True),
                )
                ce_loss = ce_fn(logits, labels)
                if use_autoencoder:
                    rec_loss = mse_fn(reconstruction, embedding)
                    loss = (
                        (1.0 - AUTOENCODER_LOSS_WEIGHT) * ce_loss
                        + AUTOENCODER_LOSS_WEIGHT * rec_loss
                    )
                else:
                    loss = ce_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            progress.set_postfix(loss=f"{running_loss / seen:.4f}")

        val_loss, val_accuracy = evaluate_supported(model, val_loader, use_autoencoder)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
        )
        key = (val_accuracy, -val_loss)
        if key > best_key:
            best_key = key
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(DEVICE)
    return model, history


def train_frozen(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    tokenizer,
    num_labels: int,
) -> tuple[IntentModel, list[dict]]:
    model = IntentModel(MODEL_NAME, num_labels, use_autoencoder=False).to(DEVICE)
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    train_embeddings = collect_outputs(model, train_texts, tokenizer)["embeddings"]
    val_embeddings = collect_outputs(model, val_texts, tokenizer)["embeddings"]

    train_data = TensorDataset(
        torch.from_numpy(train_embeddings).float(), torch.tensor(train_labels, dtype=torch.long)
    )
    train_loader = DataLoader(train_data, batch_size=512, shuffle=True)
    val_x = torch.from_numpy(val_embeddings).float().to(DEVICE)
    val_y = torch.tensor(val_labels, dtype=torch.long).to(DEVICE)
    optimizer = AdamW(model.classifier.parameters(), lr=FROZEN_HEAD_LR, weight_decay=WEIGHT_DECAY)
    ce_fn = nn.CrossEntropyLoss()
    best_state, best_key = None, (-math.inf, math.inf)
    history = []

    for epoch in range(1, FROZEN_HEAD_EPOCHS + 1):
        model.classifier.train()
        running_loss, seen = 0.0, 0
        for embeddings, labels in train_loader:
            embeddings, labels = embeddings.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model.classifier(model.dropout(embeddings))
            loss = ce_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
        model.classifier.eval()
        with torch.no_grad():
            val_logits = model.classifier(val_x)
            val_loss = ce_fn(val_logits, val_y).item()
            val_accuracy = (val_logits.argmax(dim=1) == val_y).float().mean().item()
        row = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        }
        history.append(row)
        key = (val_accuracy, -val_loss)
        if key > best_key:
            best_key = key
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.classifier.state_dict().items()
            }
        if epoch == 1 or epoch % 5 == 0 or epoch == FROZEN_HEAD_EPOCHS:
            print(
                f"epoch={epoch} train_loss={row['train_loss']:.4f} "
                f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
            )

    model.classifier.load_state_dict(best_state)
    return model, history


# %% [markdown]
# ## 5. Rejection calibration and metrics
#
# Higher values always mean “more likely supported.” For every score, the lower 5th
# percentile of supported validation scores is the rejection threshold. We report raw
# supported test accuracy, actual supported acceptance, accepted-only accuracy, OOS
# false-acceptance rate (FAR), AUROC, and OOS average precision.

# %%
def normalize_rows(array: np.ndarray) -> np.ndarray:
    return array / np.clip(np.linalg.norm(array, axis=1, keepdims=True), 1e-12, None)


def fit_centroids(embeddings: np.ndarray, labels: np.ndarray, num_labels: int) -> np.ndarray:
    normalized = normalize_rows(embeddings)
    centroids = np.stack([normalized[labels == label].mean(axis=0) for label in range(num_labels)])
    return normalize_rows(centroids)


def score_outputs(outputs: dict[str, np.ndarray], centroids: np.ndarray) -> dict[str, np.ndarray]:
    similarities = normalize_rows(outputs["embeddings"]) @ centroids.T
    return {
        "confidence": outputs["probabilities"].max(axis=1),
        "centroid_similarity": similarities.max(axis=1),
        "nearest_centroid": similarities.argmax(axis=1),
    }


def lower_quantile(values: np.ndarray, q: float) -> float:
    try:
        return float(np.quantile(values, q, method="lower"))
    except TypeError:  # NumPy < 1.22
        return float(np.quantile(values, q, interpolation="lower"))


def oos_discrimination_metrics(
    supported_scores: np.ndarray,
    oos_scores: np.ndarray,
) -> tuple[float, float]:
    labels = np.concatenate(
        [np.zeros(len(supported_scores), dtype=int), np.ones(len(oos_scores), dtype=int)]
    )
    oos_likelihood = -np.concatenate([supported_scores, oos_scores])
    return (
        float(roc_auc_score(labels, oos_likelihood)),
        float(average_precision_score(labels, oos_likelihood)),
    )


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in value).strip("_").lower()


def evaluate_rejection_rule(
    *,
    dataset_name: str,
    method: str,
    rule: str,
    threshold: float,
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    test_predictions: np.ndarray,
    oos_outputs: dict[str, dict[str, np.ndarray]],
    oos_scored: dict[str, dict[str, np.ndarray]],
    label_names: list[str],
) -> tuple[dict, list[dict]]:
    test_accept = test_scores >= threshold
    accepted_accuracy = (
        float(accuracy_score(test_labels[test_accept], test_predictions[test_accept]))
        if test_accept.any()
        else float("nan")
    )
    row = {
        "dataset": dataset_name,
        "method": method,
        "rejection_rule": rule,
        "threshold": threshold,
        "validation_acceptance": float((val_scores >= threshold).mean()),
        "supported_test_accuracy": float(accuracy_score(test_labels, test_predictions)),
        "supported_test_acceptance": float(test_accept.mean()),
        "accepted_supported_accuracy": accepted_accuracy,
    }
    error_rows = []
    for oos_type, outputs in oos_outputs.items():
        scored = oos_scored[oos_type]
        oos_scores = scored[rule]
        accepted = oos_scores >= threshold
        suffix = safe_name(oos_type)
        auroc, average_precision = oos_discrimination_metrics(test_scores, oos_scores)
        row[f"far_{suffix}"] = float(accepted.mean())
        row[f"auroc_{suffix}"] = auroc
        row[f"oos_average_precision_{suffix}"] = average_precision

        accepted_indices = np.flatnonzero(accepted)
        ranked = accepted_indices[np.argsort(oos_scores[accepted_indices])[::-1]]
        for rank, index in enumerate(ranked[:ERROR_EXAMPLES_PER_SETTING], start=1):
            error_rows.append(
                {
                    "dataset": dataset_name,
                    "method": method,
                    "rejection_rule": rule,
                    "oos_type": oos_type,
                    "rank": rank,
                    "text": outputs["texts"][index],
                    "score": float(oos_scores[index]),
                    "threshold": threshold,
                    "classifier_prediction": label_names[int(outputs["predictions"][index])],
                    "nearest_centroid": label_names[int(scored["nearest_centroid"][index])],
                }
            )
    return row, error_rows


# %% [markdown]
# ## 6. Run the complete 3×2 experiment

# %%
all_results: list[dict] = []
all_errors: list[dict] = []
all_history: list[dict] = []
all_thresholds: dict[str, dict] = {}

for dataset_key in RUN_DATASETS:
    print(f"\n{'=' * 80}\nLoading {dataset_key}\n{'=' * 80}")
    bundle = DATASET_LOADERS[dataset_key]()
    label_names = sorted(set(bundle.train.labels))
    label_to_id = {label: index for index, label in enumerate(label_names)}
    train_y = np.array([label_to_id[label] for label in bundle.train.labels], dtype=int)
    val_y = np.array([label_to_id[label] for label in bundle.validation.labels], dtype=int)
    test_y = np.array([label_to_id[label] for label in bundle.test.labels], dtype=int)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(
        f"{bundle.name}: train={len(train_y):,}, val={len(val_y):,}, "
        f"test={len(test_y):,}, intents={len(label_names)}"
    )

    for method in RUN_METHODS:
        seed_everything()
        print(f"\n--- {bundle.name} / {method} ---")
        if method == "frozen":
            model, history = train_frozen(
                bundle.train.texts,
                train_y.tolist(),
                bundle.validation.texts,
                val_y.tolist(),
                tokenizer,
                len(label_names),
            )
        else:
            model, history = train_finetuned(
                bundle.train.texts,
                train_y.tolist(),
                bundle.validation.texts,
                val_y.tolist(),
                tokenizer,
                len(label_names),
                use_autoencoder=method == "finetuned_autoencoder",
            )

        all_history.extend(
            {"dataset": bundle.name, "method": method, **row} for row in history
        )
        train_outputs = collect_outputs(model, bundle.train.texts, tokenizer)
        val_outputs = collect_outputs(model, bundle.validation.texts, tokenizer)
        test_outputs = collect_outputs(model, bundle.test.texts, tokenizer)
        oos_outputs = {}
        for oos_type, texts in bundle.oos_test.items():
            oos_outputs[oos_type] = {**collect_outputs(model, texts, tokenizer), "texts": texts}

        centroids = fit_centroids(train_outputs["embeddings"], train_y, len(label_names))
        val_scored = score_outputs(val_outputs, centroids)
        test_scored = score_outputs(test_outputs, centroids)
        oos_scored = {
            oos_type: score_outputs(outputs, centroids)
            for oos_type, outputs in oos_outputs.items()
        }

        setting_key = f"{safe_name(bundle.name)}__{method}"
        all_thresholds[setting_key] = {}
        for rule in ["confidence", "centroid_similarity"]:
            threshold = lower_quantile(
                val_scored[rule], 1.0 - TARGET_SUPPORTED_ACCEPTANCE
            )
            all_thresholds[setting_key][rule] = threshold
            result_row, error_rows = evaluate_rejection_rule(
                dataset_name=bundle.name,
                method=method,
                rule=rule,
                threshold=threshold,
                val_scores=val_scored[rule],
                test_scores=test_scored[rule],
                test_labels=test_y,
                test_predictions=test_outputs["predictions"],
                oos_outputs=oos_outputs,
                oos_scored=oos_scored,
                label_names=label_names,
            )
            all_results.append(result_row)
            all_errors.extend(error_rows)

        if SAVE_CHECKPOINTS:
            checkpoint_path = CHECKPOINT_DIR / f"{setting_key}.pt"
            torch.save(
                {
                    "model_name": MODEL_NAME,
                    "model_state_dict": {
                        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                    },
                    "label_names": label_names,
                    "use_autoencoder": method == "finetuned_autoencoder",
                    "thresholds": all_thresholds[setting_key],
                    "max_length": MAX_LENGTH,
                },
                checkpoint_path,
            )
            print(f"Saved {checkpoint_path}")

        del model, train_outputs, val_outputs, test_outputs, oos_outputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# %% [markdown]
# ## 7. Save report-ready tables, figures, and error examples

# %%
results_df = pd.DataFrame(all_results)
history_df = pd.DataFrame(all_history)
errors_df = pd.DataFrame(all_errors)

results_path = OUTPUT_DIR / "comparison_table.csv"
history_path = OUTPUT_DIR / "training_history.csv"
errors_path = OUTPUT_DIR / "selected_error_examples.csv"
thresholds_path = OUTPUT_DIR / "selected_thresholds.json"
config_path = OUTPUT_DIR / "experiment_config.json"

results_df.to_csv(results_path, index=False)
history_df.to_csv(history_path, index=False)
errors_df.to_csv(errors_path, index=False)
thresholds_path.write_text(json.dumps(all_thresholds, indent=2), encoding="utf-8")
config = {
    "seed": SEED,
    "model_name": MODEL_NAME,
    "datasets": RUN_DATASETS,
    "methods": RUN_METHODS,
    "target_supported_acceptance": TARGET_SUPPORTED_ACCEPTANCE,
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "finetune_epochs": FINETUNE_EPOCHS,
    "frozen_head_epochs": FROZEN_HEAD_EPOCHS,
    "encoder_lr": ENCODER_LR,
    "head_lr": HEAD_LR,
    "frozen_head_lr": FROZEN_HEAD_LR,
    "autoencoder_loss_weight": AUTOENCODER_LOSS_WEIGHT,
    "quick_run": QUICK_RUN,
    "clinc_commit": CLINC_COMMIT,
    "banking_commit": BANKING_COMMIT,
}
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

far_columns = [column for column in results_df.columns if column.startswith("far_")]
plot_rows = results_df.melt(
    id_vars=["dataset", "method", "rejection_rule"],
    value_vars=far_columns,
    var_name="oos_type",
    value_name="false_acceptance_rate",
).dropna()
plot_rows["setting"] = (
    plot_rows["dataset"]
    + "\n"
    + plot_rows["method"]
    + "\n"
    + plot_rows["rejection_rule"]
    + "\n"
    + plot_rows["oos_type"].str.removeprefix("far_")
)
figure_width = max(12, 0.55 * len(plot_rows))
fig, ax = plt.subplots(figsize=(figure_width, 6))
ax.bar(plot_rows["setting"], plot_rows["false_acceptance_rate"], color="#4472C4")
ax.set_ylabel("OOS false-acceptance rate (lower is better)")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=70, labelsize=8)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "false_acceptance_rates.png", dpi=180, bbox_inches="tight")
plt.show()

display_columns = [
    "dataset",
    "method",
    "rejection_rule",
    "supported_test_accuracy",
    "supported_test_acceptance",
    *far_columns,
]
print("\nFinal comparison table")
print(results_df[display_columns].round(4).to_string(index=False))
print(f"\nSaved outputs to: {OUTPUT_DIR}")
print(" - comparison_table.csv")
print(" - selected_error_examples.csv")
print(" - selected_thresholds.json")
print(" - training_history.csv")
print(" - experiment_config.json")
print(" - false_acceptance_rates.png")

