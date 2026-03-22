from torch.utils.data import Dataset, DataLoader
import pandas as pd
import torch
import torch.nn as nn
import random
import numpy as np
import os
from pathlib import Path
import librosa
from argparse import ArgumentParser
import mlflow
from datetime import datetime
import json
import sys
from torch.amp.grad_scaler import GradScaler
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from ast import literal_eval
from sklearn.metrics import classification_report

from models import SpectrogramClassifier, TwoHeadSpectrogramClassifier

from warnings import filterwarnings
filterwarnings("ignore")


############################# Helper classes #############################
class Config:
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SpectrogramConfig:
    pass


class BirdClefDataset(Dataset):
    def __init__(
        self,
        data_df: pd.DataFrame,
        classes_list: list[str],
        is_train: bool,
        sample_rate: int = 32000,
        duration: float | None = None,
    ):
        self.data_df = data_df.reset_index(drop=True)
        self.classes_map = {class_name: i for i, class_name in enumerate(classes_list)}
        self.is_train = is_train
        self.sample_rate = sample_rate
        self.duration = duration

    def __len__(self):
        return len(self.data_df)

    def tile_audio(self, signal, target_len):
        """Repeat audio and randomly crop to target length"""
        if len(signal) >= target_len:
            if self.is_train:
                start = random.randint(0, len(signal) - target_len)
            else:
                start = 0
            return signal[start:start + target_len]

        # Tile (repeat)
        reps = int(np.ceil(target_len / len(signal)))
        signal = np.tile(signal, reps)

        # Random crop after tiling (important!)
        max_start = len(signal) - target_len
        if self.is_train:
            start = random.randint(0, max_start)
        else:
            start = 0

        return signal[start:start + target_len]

    def get_audio_signal(self, audio_path: str):
        signal, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)

        if self.duration is not None:
            target_len = int(self.sample_rate * self.duration)
            signal = self.tile_audio(signal, target_len)

        return signal.astype(np.float32)

    def __getitem__(self, idx):
        row = self.data_df.iloc[idx]

        audio_signal = self.get_audio_signal(audio_path=row["audio_path"])

        label = torch.zeros(len(self.classes_map), dtype=torch.float32)
        for class_name in row["labels"]:
            if class_name in self.classes_map:
                label[self.classes_map[class_name]] = 1.0

        return torch.tensor(audio_signal, dtype=torch.float32), label


############################# Helper functions #############################
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("seed set:", seed)


def competition_metric(y_preds: torch.Tensor, y_true: torch.Tensor) -> float:
    y_preds = y_preds.detach().cpu().numpy()
    y_true = y_true.detach().cpu().numpy()

    # ensure binary targets
    y_true = (y_true > 0).astype(float)

    # valid classes: at least one positive AND one negative
    valid = np.logical_and(
        y_true.sum(axis=0) > 0,
        y_true.sum(axis=0) < len(y_true)
    )

    if not valid.any():
        return 0.0

    return float(
        roc_auc_score(
            y_true[:, valid],
            y_preds[:, valid],
            average="macro"
        )
    )

def multiclass_accuracy(y_preds: torch.Tensor, y_true: torch.Tensor) -> float:
    y_preds = y_preds.detach().cpu()
    y_true = y_true.detach().cpu()

    pred_labels = torch.argmax(y_preds, dim=1)
    true_labels = torch.argmax(y_true, dim=1)

    correct = (pred_labels == true_labels).float().mean()

    return correct.item()

def collate_fn(batch):
    audios, labels = zip(*batch)

    lengths = [x.shape[0] for x in audios]
    max_len = max(lengths)

    padded_audios = []
    for x in audios:
        if x.shape[0] < max_len:
            pad = torch.zeros(max_len - x.shape[0], dtype=x.dtype)
            x = torch.cat([x, pad], dim=0)
        padded_audios.append(x)

    audios = torch.stack(padded_audios, dim=0)
    labels = torch.stack(labels, dim=0)
    return audios, labels


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    scaler=None,
    scheduler=None,
    use_amp=False,
) -> tuple[float, float, float]:
    model.train()

    running_loss = 0.0
    preds_all = []
    targets_all = []

    pbar = tqdm(train_loader, desc="Train", leave=False)
    for audios, targets in pbar:
        audios = audios.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(audios)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(audios)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
            scheduler.step()

        probs = torch.sigmoid(logits).detach()

        running_loss += loss.item() * audios.size(0)
        preds_all.append(probs.cpu())
        targets_all.append(targets.detach().cpu())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    preds_all = torch.cat(preds_all, dim=0)
    targets_all = torch.cat(targets_all, dim=0)

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_score = competition_metric(preds_all, targets_all)
    acc = multiclass_accuracy(preds_all, targets_all)

    return epoch_loss, epoch_score, acc


@torch.no_grad()
def val_one_epoch(
    model,
    val_loader,
    criterion,
    device,
    use_amp=False,
) -> tuple[float, float, float, torch.Tensor, torch.Tensor]:
    model.eval()

    running_loss = 0.0
    preds_all = []
    targets_all = []

    pbar = tqdm(val_loader, desc="Val", leave=False)
    for audios, targets in pbar:
        audios = audios.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(audios)
                loss = criterion(logits, targets)
        else:
            logits = model(audios)
            loss = criterion(logits, targets)

        probs = torch.sigmoid(logits)

        running_loss += loss.item() * audios.size(0)
        preds_all.append(probs.cpu())
        targets_all.append(targets.cpu())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    preds_all = torch.cat(preds_all, dim=0)
    targets_all = torch.cat(targets_all, dim=0)

    epoch_loss = running_loss / len(val_loader.dataset)
    epoch_score = competition_metric(preds_all, targets_all)
    acc = multiclass_accuracy(preds_all, targets_all)

    return epoch_loss, epoch_score, acc, preds_all, targets_all


def build_spec_cfg(args):
    cfg = SpectrogramConfig()
    cfg.channels = args.channels
    cfg.top_db = args.top_db
    cfg.sample_rate = args.sample_rate
    cfg.n_fft = args.n_fft
    cfg.hop_length = args.hop_length
    cfg.n_mels = args.n_mels
    cfg.fmin = args.f_min
    cfg.fmax = args.f_max
    cfg.mel_scale = args.mel_scale
    cfg.pad_mode = args.pad_mode
    cfg.power = args.power
    cfg.norm = args.norm
    cfg.center = args.center
    cfg.image_shape = (args.img_size, args.img_size)
    return cfg


def get_split_df(tax_df, train_df, train_add_df, n_splits):
    data_df = pd.concat(
        [
            train_df[["audio_path", "labels"]],
            train_add_df[["audio_path", "labels"]],
        ],
        axis=0,
        ignore_index=True,
    ).copy()

    data_df["labels"] = data_df["labels"].apply(literal_eval)
    data_df["num_labels"] = data_df["labels"].apply(len)

    class_name_mapper = dict(tax_df[["primary_label", "class_name"]].values.tolist())
    data_df["class_names"] = data_df["labels"].apply(
        lambda labels: [class_name_mapper[class_name] for class_name in labels]
    )
    data_df["num_classes"] = data_df["class_names"].apply(lambda x: len(set(x)))

    classes = tax_df.primary_label.tolist()
    class_to_idx = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(data_df), len(classes)), dtype=np.uint8)

    for i, labels in enumerate(data_df["labels"]):
        for cls in labels:
            Y[i, class_to_idx[cls]] = 1

    mskf = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    data_df["fold"] = -1
    for fold, (_, val_idx) in enumerate(mskf.split(data_df, Y)):
        data_df.loc[val_idx, "fold"] = fold

    return data_df

def save_fold_classification_report(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    classes_list: list[str],
    fold: int,
    threshold: float = 0.5,
    save_dir: str = "analysis/reports",
):
    """
    y_true:  (N, C) multi-hot ground truth
    y_probs: (N, C) sigmoid probabilities
    """
    y_pred = (y_probs >= threshold).astype(np.uint8)

    report = classification_report(
        y_true,
        y_pred,
        target_names=classes_list,
        zero_division=0,
        digits=4,
    )

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    report_path = Path(save_dir) / f"classification_report_fold_{fold}.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Fold: {fold}\n")
        f.write(f"Threshold: {threshold}\n\n")
        f.write(report)

    mlflow.log_artifact(str(report_path), artifact_path=f"fold_{fold}")
    print(f"Saved classification report to: {report_path}")

if __name__ == "__main__":
    parser = ArgumentParser("BirdClef-2026 trainer")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--exp-name", type=str, default="BirdClef-2026")
    parser.add_argument("--backbone", type=str, default="vit_base_patch16_224")
    parser.add_argument("--mlflow-tracking-uri", type=str, default = "http://localhost:5000/")
    parser.add_argument("--tax-df-path", type=str, default="/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/taxonomy.csv")
    parser.add_argument("--train-path", type = str, default = "/home/hotson/kaggle_work/birdclef-2026/Data/training_data/train.csv")
    parser.add_argument("--train-soundscapes-path", type=str, default="/home/hotson/kaggle_work/birdclef-2026/Data/training_data/train_add_df.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lr-scheduler", choices=["none", "cosine", "onecycle"], default="none")
    parser.add_argument("--arch-type", choices = [
        "spectrogram_classifier",
        "twoheadspectrogram_classifier"
    ])
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--clip-duration", type=float, default=10.0)
    parser.add_argument("--sample-rate", type=int, default=32000)

    # spectrogram args
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--top-db", type=float, default=80.0)
    parser.add_argument("--n-fft", type=int, default=2048)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--n-mels", type=int, default=256)
    parser.add_argument("--f-min", type=float, default=20.0)
    parser.add_argument("--f-max", type=float, default=16000.0)
    parser.add_argument("--mel-scale", type=str, default="htk")
    parser.add_argument("--pad-mode", type=str, default="constant")
    parser.add_argument("--power", type=float, default=2.0)
    parser.add_argument("--norm", type=str, default="slaney")
    parser.add_argument("--center", action="store_true")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--freeze-backbone", action="store_false")

    args = parser.parse_args()

    set_seed(args.seed)

    mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.enable_system_metrics_logging()
    mlflow.set_experiment(args.exp_name)

    # Creating training dataset
    train_soundscapes_path = Path(args.train_soundscapes_path)
    tax_df_path = Path(args.tax_df_path)
    train_df_path = Path(args.train_path)

    tax_df = pd.read_csv(tax_df_path)
    train_add_df = pd.read_csv(train_soundscapes_path)
    train_df = pd.read_csv(train_df_path)

    data_df = get_split_df(tax_df, train_df, train_add_df, args.folds)

    # Creating output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_out_dir = Path("runs") / f"{args.exp_name}_{timestamp}"
    run_out_dir.mkdir(parents=True, exist_ok=True)

    with open(run_out_dir / "cli_args.json", "w", encoding="utf-8") as f:
        json.dump({"argv": sys.argv, "parsed": vars(args)}, f, indent=2, sort_keys=True)

    classes = tax_df.primary_label.values.tolist()
    spec_cfg = build_spec_cfg(args)

    all_fold_scores = []

    parent_run_name = f"train:{timestamp}_{args.arch_type}_{args.backbone}"
    with mlflow.start_run(run_name=parent_run_name):
        mlflow.log_params(vars(args))
        for fold in range(args.folds):
            train_df = data_df[data_df["fold"] != fold].reset_index(drop=True)
            val_df = data_df[data_df["fold"] == fold].reset_index(drop=True)

            print(f"\n========== FOLD {fold + 1}/{args.folds} ==========")
            print(f"Train size: {len(train_df)} | Val size: {len(val_df)}")

            train_ds = BirdClefDataset(
                data_df=train_df,
                classes_list=classes,
                is_train=True,
                sample_rate=args.sample_rate,
                duration=args.clip_duration,
            )
            val_ds = BirdClefDataset(
                data_df=val_df,
                classes_list=classes,
                is_train=False,
                sample_rate=args.sample_rate,
                duration=args.clip_duration,
            )

            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                pin_memory=True,
                drop_last=False,
                num_workers=args.num_workers,
                collate_fn=collate_fn,
                persistent_workers=True
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                pin_memory=True,
                drop_last=False,
                num_workers=2 * args.num_workers,
                collate_fn=collate_fn,
                persistent_workers=True
            )

            if args.arch_type == "spectrogram_classifier":
                model = SpectrogramClassifier.SpectrogramClassifier(
                    backbone_name=args.backbone,
                    spec_cfg=spec_cfg,
                    num_classes=len(classes),
                    freeze_backbone=args.freeze_backbone,
                ).to(Config.device)
            elif args.arch_type == "twoheadspectrogram_classifier":
                model = TwoHeadSpectrogramClassifier.TwoHeadSpectrogramClassifier(
                    backbone_name=args.backbone,
                    spec_cfg=spec_cfg,
                    num_classes=len(classes),
                    freeze_backbone=args.freeze_backbone,
                ).to(Config.device)
            else:
                raise Exception(f"arch_type: {args.arch_type} not Found")

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=args.lr,
                weight_decay=args.weight_decay,
            )

            criterion = nn.BCEWithLogitsLoss()

            use_amp = Config.device.type == "cuda"
            scaler = GradScaler("cuda", enabled=use_amp)

            scheduler = None
            warmup_epochs = max(0, int(args.warmup_epochs))

            if args.lr_scheduler == "cosine":
                if warmup_epochs >= args.epochs:
                    raise ValueError("--warmup-epochs must be < total epochs for cosine schedule.")
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, args.epochs - warmup_epochs),
                )
            elif args.lr_scheduler == "onecycle":
                scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=args.lr,
                    epochs=args.epochs,
                    steps_per_epoch=len(train_loader),
                    pct_start=0.1,
                )

            best_score = -1e18
            epochs_since_best = 0
            best_ckpt_path = run_out_dir / f"{args.arch_type}_fold{fold}.pt"
            history = []

            train_df.to_csv(run_out_dir / f"train_fold{fold}.csv", index=False)
            val_df.to_csv(run_out_dir / f"val_fold{fold}.csv", index=False)

            with mlflow.start_run(run_name=f"fold_{fold}", nested=True):
                mlflow.log_param("fold", fold)
                mlflow.log_param("num_classes", len(classes))
                mlflow.log_artifact(str(run_out_dir / "cli_args.json"))
                mlflow.log_artifact(str(run_out_dir / f"train_fold{fold}.csv"))
                mlflow.log_artifact(str(run_out_dir / f"val_fold{fold}.csv"))

                for epoch in range(args.epochs):
                    print(f"\nFold {fold} | Epoch {epoch + 1}/{args.epochs}")

                    train_loss, train_score, train_acc = train_one_epoch(
                        model=model,
                        train_loader=train_loader,
                        optimizer=optimizer,
                        criterion=criterion,
                        device=Config.device,
                        scaler=scaler,
                        scheduler=scheduler,
                        use_amp=use_amp,
                    )

                    val_loss, val_score, val_acc, _, _ = val_one_epoch(
                        model=model,
                        val_loader=val_loader,
                        criterion=criterion,
                        device=Config.device,
                        use_amp=use_amp,
                    )

                    if scheduler is not None and isinstance(
                        scheduler, torch.optim.lr_scheduler.CosineAnnealingLR
                    ):
                        scheduler.step()

                    current_lr = optimizer.param_groups[0]["lr"]

                    print(
                        f"train_loss={train_loss:.5f} | train_score={train_score:.5f} | train_acc={train_acc:.5f} | "
                        f"val_loss={val_loss:.5f} | val_score={val_score:.5f} | val_acc={val_acc:.5f} | lr={current_lr:.7f}"
                    )

                    mlflow.log_metric("train_loss", train_loss, step=epoch)
                    mlflow.log_metric("train_score", train_score, step=epoch)
                    mlflow.log_metric("train_acc", train_acc, step=epoch)
                    mlflow.log_metric("val_loss", val_loss, step=epoch)
                    mlflow.log_metric("val_score", val_score, step=epoch)
                    mlflow.log_metric("val_acc", val_acc, step=epoch)
                    mlflow.log_metric("lr", current_lr, step=epoch)

                    history.append({
                        "epoch": epoch + 1,
                        "train_loss": train_loss,
                        "train_score": train_score,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_score": val_score,
                        "val_score": val_score,
                        "lr": current_lr,
                    })

                    if val_score > best_score:
                        best_score = val_score
                        epochs_since_best = 0

                        torch.save(
                            {
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "epoch": epoch + 1,
                                "best_score": best_score,
                                "args": vars(args),
                                "classes": classes,
                            },
                            best_ckpt_path,
                        )

                        mlflow.log_metric("best_val_score", best_score, step=epoch)
                    else:
                        epochs_since_best += 1

                history_path = run_out_dir / f"history_fold{fold}.json"
                with open(history_path, "w", encoding="utf-8") as f:
                    json.dump(history, f, indent=2)

                mlflow.log_artifact(str(history_path))
                if best_ckpt_path.exists():
                    mlflow.log_artifact(str(best_ckpt_path))
                
                all_targets = []
                all_probs = []

                model.eval()
                with torch.no_grad():
                    for x, y in val_loader:
                        x = x.to(Config.device)
                        y = y.to(Config.device)

                        with torch.autocast(device_type="cuda", enabled=use_amp):
                            logits = model(x)
                        probs = torch.sigmoid(logits)

                        all_targets.append(y.cpu().numpy())
                        all_probs.append(probs.cpu().numpy())

                y_true = np.concatenate(all_targets, axis=0)
                y_probs = np.concatenate(all_probs, axis=0)

                save_fold_classification_report(
                    y_true=y_true,
                    y_probs=y_probs,
                    classes_list=tax_df.primary_label.tolist(),
                    fold=fold,
                    threshold=0.5,
                )

            all_fold_scores.append(best_score)
            print(f"Best val score for fold {fold}: {best_score:.5f}")

        cv_score = float(np.mean(all_fold_scores))
        print(f"\n========== CV ==========")
        print(f"Fold scores: {all_fold_scores}")
        print(f"Mean CV score: {cv_score:.5f}")

        summary = {
            "fold_scores": all_fold_scores,
            "cv_score": cv_score,
        }
        with open(run_out_dir / "cv_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if all_fold_scores:
            mlflow.log_metric("cv_mean_score", float(np.mean(all_fold_scores)))
            mlflow.log_metric("cv_std_score", float(np.std(all_fold_scores)))