from pathlib import Path
import argparse
import json
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
import torch.nn.functional as F

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None


FAKE_METHODS = [
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PrecomputedFeatureDataset(Dataset):
    def __init__(self, index_csv: str, split: str):
        self.df = pd.read_csv(index_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        payload = torch.load(
            row["feature_path"],
            map_location="cpu",
            weights_only=False,
        )

        return {
            "features": payload["features"].float(),             # [K, L, D]
            "static_logits": payload["static_logits"].float(),   # [K, L]
            "label": torch.tensor(payload["label"], dtype=torch.float32),
            "method": payload["method"],
            "video_path": payload["video_path"],
        }


class BalancedFeatureBatchSampler(Sampler):
    def __init__(self, df: pd.DataFrame, batch_size: int, seed: int = 42):
        if batch_size % 2 != 0:
            raise ValueError("batch_size must be even.")

        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.real_per_batch = batch_size // 2
        self.fake_per_batch = batch_size // 2
        self.seed = seed
        self.epoch = 0

        self.real_indices = self.df.index[self.df["label"] == 0].tolist()
        fake_df = self.df[self.df["label"] == 1]

        self.fake_by_method = {}
        for method in sorted(fake_df["method"].unique()):
            self.fake_by_method[method] = fake_df.index[fake_df["method"] == method].tolist()

        self.fake_methods = sorted(self.fake_by_method.keys())
        self.batches_per_epoch = math.ceil(len(self.real_indices) / self.real_per_batch)

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        real_pool = self.real_indices.copy()
        rng.shuffle(real_pool)
        real_ptr = 0

        fake_pools = {}
        fake_ptrs = {}

        for method in self.fake_methods:
            pool = self.fake_by_method[method].copy()
            rng.shuffle(pool)
            fake_pools[method] = pool
            fake_ptrs[method] = 0

        method_cycle = self.fake_methods.copy()
        rng.shuffle(method_cycle)
        method_ptr = 0

        def draw_fake(method):
            if fake_ptrs[method] >= len(fake_pools[method]):
                rng.shuffle(fake_pools[method])
                fake_ptrs[method] = 0

            idx = fake_pools[method][fake_ptrs[method]]
            fake_ptrs[method] += 1
            return idx

        for _ in range(self.batches_per_epoch):
            batch = []

            for _ in range(self.real_per_batch):
                if real_ptr >= len(real_pool):
                    rng.shuffle(real_pool)
                    real_ptr = 0

                batch.append(real_pool[real_ptr])
                real_ptr += 1

            for _ in range(self.fake_per_batch):
                if method_ptr >= len(method_cycle):
                    rng.shuffle(method_cycle)
                    method_ptr = 0

                method = method_cycle[method_ptr]
                method_ptr += 1
                batch.append(draw_fake(method))

            rng.shuffle(batch)
            yield batch


class MLPHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class AttentionSegmentAggregator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()

        self.score_net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, segment_features):
        scores = self.score_net(segment_features).squeeze(-1)  # [B, K]
        weights = torch.softmax(scores, dim=1)
        video_feature = (segment_features * weights.unsqueeze(-1)).sum(dim=1)
        return video_feature, weights


def mil_segment_loss_each(segment_logits, labels, topk_ratio=0.5):
    segment_logits = segment_logits.float()
    labels = labels.float()

    B, K = segment_logits.shape

    loss_each = torch.zeros(B, device=segment_logits.device, dtype=torch.float32)

    real_mask = labels == 0
    fake_mask = labels == 1

    if real_mask.any():
        real_logits = segment_logits[real_mask]
        real_targets = torch.zeros_like(real_logits)
        real_loss = nn.functional.binary_cross_entropy_with_logits(
            real_logits,
            real_targets,
            reduction="none",
        ).mean(dim=1)
        loss_each[real_mask] = real_loss

    if fake_mask.any():
        fake_logits = segment_logits[fake_mask]
        k_top = max(1, int(K * topk_ratio))
        topk_logits = fake_logits.topk(k_top, dim=1).values
        fake_targets = torch.ones_like(topk_logits)

        fake_loss = nn.functional.binary_cross_entropy_with_logits(
            topk_logits,
            fake_targets,
            reduction="none",
        ).mean(dim=1)
        loss_each[fake_mask] = fake_loss

    return loss_each

def real_false_positive_penalty(
    segment_logits: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    """
    Penalize fake-looking segment logits on real videos.

    segment_logits: [B, K]
    labels: [B], 0 = real, 1 = fake
    """
    real_mask = labels == 0

    if not real_mask.any():
        return torch.zeros((), device=segment_logits.device)

    real_logits = segment_logits[real_mask]

    # Softplus is a smooth version of max(0, real_logit - margin).
    return F.softplus(real_logits - margin).mean()

def method_weights(methods, labels, device):
    weights = torch.ones_like(labels, device=device)

    for i, method in enumerate(methods):
        if method == "NeuralTextures":
            weights[i] = 2.0
        elif method == "Face2Face":
            weights[i] = 1.2
        elif method == "FaceSwap":
            weights[i] = 1.0
        elif method == "Deepfakes":
            weights[i] = 0.8
        elif method == "FaceShifter":
            weights[i] = 0.8
        else:
            weights[i] = 1.0

    return weights

class GRUTemporalHead(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        attention_hidden_dim: int = 128,
    ):
        super().__init__()

        self.local_gru = nn.GRU(
            input_size=feature_dim * 2,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        segment_dim = hidden_dim * 2

        self.delta_head = MLPHead(
            input_dim=segment_dim,
            hidden_dim=256,
            dropout=dropout,
        )

        self.attn = AttentionSegmentAggregator(
            input_dim=segment_dim,
            hidden_dim=attention_hidden_dim,
            dropout=dropout,
        )

        self.temporal_mix = nn.Parameter(torch.tensor(-2.0))
        self.attention_mix = nn.Parameter(torch.tensor(-2.0))

    def forward(self, features, static_logits):
        """
        features: [B, K, L, D]
        static_logits: [B, K, L]
        """
        B, K, L, D = features.shape

        diffs = torch.zeros_like(features)

        if L > 1:
            diffs[:, :, 1:, :] = features[:, :, 1:, :] - features[:, :, :-1, :]
            diffs[:, :, 0, :] = diffs[:, :, 1, :]

        x = torch.cat([features, diffs], dim=-1) # [B, K, L, 2D]
        x = x.view(B * K, L, 2 * D)

        out, _ = self.local_gru(x)

        segment_features = out.mean(dim=1) # [B*K, 2H]
        temporal_delta = self.delta_head(segment_features).squeeze(-1)
        temporal_delta = temporal_delta.view(B, K)

        center_idx = L // 2
        static_segment_logits = static_logits[:, :, center_idx]

        alpha = torch.sigmoid(self.temporal_mix)
        segment_logits = static_segment_logits + alpha * temporal_delta

        segment_features = segment_features.view(B, K, -1)

        _, attention_weights = self.attn(segment_features)

        attn_video_logits = (segment_logits * attention_weights).sum(dim=1)
        mean_video_logits = segment_logits.mean(dim=1)

        mix = torch.sigmoid(self.attention_mix)

        video_logits = (
            (1.0 - mix) * mean_video_logits
            + mix * attn_video_logits
        )

        return {
            "segment_logits": segment_logits,
            "video_logits": video_logits,
            "attention_weights": attention_weights,
            "temporal_mix": alpha.detach(),
            "attention_mix": mix.detach(),
        }
    
class SegmentTransformerHead(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        model_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        max_segments: int = 64,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.pos_embed = nn.Parameter(torch.zeros(1, max_segments, model_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.delta_head = MLPHead(
            input_dim=model_dim,
            hidden_dim=256,
            dropout=dropout,
        )

        self.attn = AttentionSegmentAggregator(
            input_dim=model_dim,
            hidden_dim=128,
            dropout=dropout,
        )

        self.temporal_mix = nn.Parameter(torch.tensor(-2.0))
        self.attention_mix = nn.Parameter(torch.tensor(-2.0))

    def forward(self, features, static_logits):
        """
        features: [B, K, L, D]
        static_logits: [B, K, L]
        """
        B, K, L, D = features.shape

        center_idx = L // 2

        center_features = features[:, :, center_idx, :] # [B, K, D]

        diffs = torch.zeros_like(features)

        if L > 1:
            diffs[:, :, 1:, :] = features[:, :, 1:, :] - features[:, :, :-1, :]
            diffs[:, :, 0, :] = diffs[:, :, 1, :]

        diff_summary = diffs.mean(dim=2) # [B, K, D]

        segment_input = torch.cat(
            [center_features, diff_summary],
            dim=-1,
        ) # [B, K, 2D]

        x = self.input_proj(segment_input)

        x = x + self.pos_embed[:, :K, :]

        x = self.encoder(x) # [B, K, M]

        temporal_delta = self.delta_head(x).squeeze(-1) # [B, K]

        static_segment_logits = static_logits[:, :, center_idx]

        alpha = torch.sigmoid(self.temporal_mix)
        segment_logits = static_segment_logits + alpha * temporal_delta

        _, attention_weights = self.attn(x)

        attn_video_logits = (segment_logits * attention_weights).sum(dim=1)
        mean_video_logits = segment_logits.mean(dim=1)

        mix = torch.sigmoid(self.attention_mix)

        video_logits = (
            (1.0 - mix) * mean_video_logits
            + mix * attn_video_logits
        )

        return {
            "segment_logits": segment_logits,
            "video_logits": video_logits,
            "attention_weights": attention_weights,
            "temporal_mix": alpha.detach(),
            "attention_mix": mix.detach(),
        }
    
def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    epoch,
    segment_loss_weight=0.1,
    topk_ratio=0.5,
    grad_clip_norm=1.0,
    use_method_weights=False,
    real_fp_weight=0.0,
    real_fp_margin=0.0,
):
    model.train()

    criterion_none = nn.BCEWithLogitsLoss(reduction="none")

    total_loss = 0.0
    total_videos = 0

    pbar = tqdm(loader, desc=f"Train epoch {epoch}", leave=False)

    for batch in pbar:
        features = batch["features"].to(device, non_blocking=True)
        static_logits = batch["static_logits"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(features, static_logits)

        segment_logits = outputs["segment_logits"]
        video_logits = outputs["video_logits"]

        loss_video_each = criterion_none(video_logits, labels)

        loss_segment_each = mil_segment_loss_each(
            segment_logits=segment_logits,
            labels=labels,
            topk_ratio=topk_ratio,
        )

        if use_method_weights:
            weights = method_weights(
                methods=batch["method"],
                labels=labels,
                device=device,
            )
        else:
            weights = torch.ones_like(labels, device=device)

        loss_video = (loss_video_each * weights).mean()
        loss_segment = (loss_segment_each * weights).mean()
        
        loss_real_fp = real_false_positive_penalty(
            segment_logits=segment_logits,
            labels=labels,
            margin=real_fp_margin,
        )
        
        loss = (
            loss_video
            + segment_loss_weight * loss_segment
            + real_fp_weight * loss_real_fp
        )

        loss.backward()

        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()

        batch_size = features.size(0)
        total_loss += float(loss.item()) * batch_size
        total_videos += batch_size

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            video=f"{loss_video.item():.4f}",
            seg=f"{loss_segment.item():.4f}",
            fp=f"{loss_real_fp.item():.4f}",
        )

    return total_loss / max(total_videos, 1)

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    split_name,
    threshold=0.5,
    segment_loss_weight=0.1,
    topk_ratio=0.5,
):
    model.eval()

    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_videos = 0

    all_labels = []
    all_probs = []
    all_methods = []

    prediction_rows = []

    for batch in tqdm(loader, desc=f"Eval {split_name}", leave=False):
        features = batch["features"].to(device, non_blocking=True)
        static_logits = batch["static_logits"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        outputs = model(features, static_logits)

        segment_logits = outputs["segment_logits"]
        video_logits = outputs["video_logits"]

        loss_video = criterion(video_logits, labels)

        loss_segment_each = mil_segment_loss_each(
            segment_logits=segment_logits,
            labels=labels,
            topk_ratio=topk_ratio,
        )

        loss_segment = loss_segment_each.mean()

        loss = loss_video + segment_loss_weight * loss_segment

        probs = torch.sigmoid(video_logits)

        batch_labels = labels.detach().cpu().numpy().astype(int)
        batch_probs = probs.detach().cpu().numpy()
        batch_methods = list(batch["method"])
        batch_paths = list(batch["video_path"])

        attn_weights = outputs.get("attention_weights", None)
        attn_mix = outputs.get("attention_mix", None)
        temporal_mix = outputs.get("temporal_mix", None)

        for i, (path, label, prob, method) in enumerate(
            zip(batch_paths, batch_labels, batch_probs, batch_methods)
        ):
            row = {
                "video_path": path,
                "label": int(label),
                "method": method,
                "prob": float(prob),
            }

            if attn_weights is not None:
                row["attention_weights"] = json.dumps(
                    attn_weights[i].detach().cpu().tolist()
                )

            if attn_mix is not None:
                row["attention_mix"] = float(attn_mix.detach().cpu())

            if temporal_mix is not None:
                row["temporal_mix"] = float(temporal_mix.detach().cpu())

            prediction_rows.append(row)

        batch_size = features.size(0)
        total_loss += float(loss.item()) * batch_size
        total_videos += batch_size

        all_labels.extend(batch_labels.tolist())
        all_probs.extend(batch_probs.tolist())
        all_methods.extend(batch_methods)

    labels_np = np.asarray(all_labels, dtype=np.int64)
    probs_np = np.asarray(all_probs, dtype=np.float32)

    preds_np = (probs_np >= threshold).astype(np.int64)
    methods_np = np.asarray(all_methods)

    accuracy = float((preds_np == labels_np).mean())

    auc = None
    if roc_auc_score is not None and len(np.unique(labels_np)) == 2:
        auc = float(roc_auc_score(labels_np, probs_np))

    real_mask = labels_np == 0
    fake_mask = labels_np == 1

    real_accuracy = float((preds_np[real_mask] == 0).mean())
    fake_recall = float((preds_np[fake_mask] == 1).mean())

    per_method_recall = {}

    for method in sorted(set(all_methods)):
        if method == "real":
            continue

        mask = methods_np == method
        per_method_recall[method] = float((preds_np[mask] == 1).mean())

    return {
        "split": split_name,
        "loss": total_loss / max(total_videos, 1),
        "accuracy": accuracy,
        "auc": auc,
        "real_accuracy": real_accuracy,
        "fake_recall": fake_recall,
        "per_method_recall": per_method_recall,
        "num_videos": int(total_videos),
        "predictions": prediction_rows,
    }

def find_best_threshold_from_predictions(predictions):
    df = pd.DataFrame(predictions)

    labels = df["label"].values
    probs = df["prob"].values

    best_threshold = 0.5
    best_score = -1.0

    for threshold in np.linspace(0.05, 0.95, 181):
        preds = (probs >= threshold).astype(int)

        real_mask = labels == 0
        fake_mask = labels == 1

        real_acc = (preds[real_mask] == 0).mean()
        fake_recall = (preds[fake_mask] == 1).mean()

        balanced_acc = 0.5 * (real_acc + fake_recall)

        if balanced_acc > best_score:
            best_score = balanced_acc
            best_threshold = float(threshold)

    return best_threshold, best_score

def find_threshold_at_min_specificity_from_predictions(
    predictions,
    min_specificity: float = 0.92,
):
    df = pd.DataFrame(predictions)

    labels = df["label"].values
    probs = df["prob"].values

    best_threshold = 0.5
    best_fake_recall = -1.0
    best_specificity = -1.0

    for threshold in np.linspace(0.05, 0.95, 181):
        preds = (probs >= threshold).astype(int)

        real_mask = labels == 0
        fake_mask = labels == 1

        specificity = (preds[real_mask] == 0).mean()
        fake_recall = (preds[fake_mask] == 1).mean()

        if specificity >= min_specificity and fake_recall > best_fake_recall:
            best_threshold = float(threshold)
            best_fake_recall = float(fake_recall)
            best_specificity = float(specificity)

    if best_fake_recall >= 0:
        return best_threshold, best_fake_recall, best_specificity, "fixed_specificity"

    # Fallback if no threshold reaches the requested specificity.
    best_score = -1.0

    for threshold in np.linspace(0.05, 0.95, 181):
        preds = (probs >= threshold).astype(int)

        real_mask = labels == 0
        fake_mask = labels == 1

        specificity = (preds[real_mask] == 0).mean()
        fake_recall = (preds[fake_mask] == 1).mean()

        balanced_acc = 0.5 * (specificity + fake_recall)

        if balanced_acc > best_score:
            best_score = float(balanced_acc)
            best_threshold = float(threshold)
            best_fake_recall = float(fake_recall)
            best_specificity = float(specificity)

    return best_threshold, best_fake_recall, best_specificity, "fallback_balanced"

def print_metrics(metrics):
    print(f"\n{metrics['split']} metrics")
    print("-" * 80)
    print(f"loss:          {metrics['loss']:.4f}")
    print(f"accuracy:      {metrics['accuracy']:.4f}")

    if metrics["auc"] is not None:
        print(f"AUROC:         {metrics['auc']:.4f}")

    print(f"real accuracy: {metrics['real_accuracy']:.4f}")
    print(f"fake recall:   {metrics['fake_recall']:.4f}")

    print("\nPer-method fake recall:")
    for method, recall in metrics["per_method_recall"].items():
        print(f"  {method:20s}: {recall:.4f}")

    print("-" * 80)


def save_checkpoint(path, model, optimizer, epoch, best_score, args):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "args": vars(args),
            "head": args.head,
        },
        path,
    )


def load_checkpoint(path, model, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--features-index", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--head", choices=["gru", "transformer"], default="gru")

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--model-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--segment-loss-weight", type=float, default=0.1)
    parser.add_argument("--topk-ratio", type=float, default=0.5)
    
    parser.add_argument("--real-fp-weight", type=float, default=0.0)
    parser.add_argument("--real-fp-margin", type=float, default=0.0)
    
    parser.add_argument(
        "--selection-min-specificity",
        type=float,
        default=0.90,
        help="Select checkpoint by maximizing fake recall while validation specificity is at least this value.",
    )

    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true")
    
    parser.add_argument("--use-method-weights", action="store_true")

    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    val_dataset = PrecomputedFeatureDataset(args.features_index, "val")
    test_dataset = PrecomputedFeatureDataset(args.features_index, "test")
    
    if args.eval_only:
        sample_dataset = val_dataset if len(val_dataset) > 0 else test_dataset
        if len(sample_dataset) == 0:
            raise RuntimeError("No val/test samples found in features index.")
        sample = sample_dataset[0]
        feature_dim = sample["features"].shape[-1]
        train_loader = None
    else:
        train_dataset = PrecomputedFeatureDataset(args.features_index, "train")
        if len(train_dataset) == 0:
            raise RuntimeError("Training split is empty.")
    
        sample = train_dataset[0]
        feature_dim = sample["features"].shape[-1]
    
        train_sampler = BalancedFeatureBatchSampler(
            train_dataset.df,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.head == "gru":
        model = GRUTemporalHead(
            feature_dim=feature_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )
    else:
        model = SegmentTransformerHead(
            feature_dim=feature_dim,
            model_dim=args.model_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    best_score = -float("inf")
    best_threshold = 0.5
    best_path = output_dir / "best.pt"

    if args.eval_only:
        load_checkpoint(best_path, model, device)

        with open(output_dir / "best_threshold.json", "r") as f:
            threshold_data = json.load(f)

        threshold = threshold_data["best_threshold"]

        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            split_name="test",
            threshold=threshold,
            segment_loss_weight=args.segment_loss_weight,
            topk_ratio=args.topk_ratio,
        )

        pd.DataFrame(test_metrics["predictions"]).to_csv(
            output_dir / "test_predictions.csv",
            index=False,
        )

        metrics_for_json = dict(test_metrics)
        metrics_for_json.pop("predictions", None)

        with open(output_dir / "test_metrics.json", "w") as f:
            json.dump(metrics_for_json, f, indent=2)

        print_metrics(test_metrics)
        return

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            segment_loss_weight=args.segment_loss_weight,
            topk_ratio=args.topk_ratio,
            use_method_weights=args.use_method_weights,
            real_fp_weight=args.real_fp_weight,
            real_fp_margin=args.real_fp_margin,
        )

        print(f"train loss: {train_loss:.4f}")

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            split_name="val",
            threshold=0.5,
            segment_loss_weight=args.segment_loss_weight,
            topk_ratio=args.topk_ratio,
        )
        
        pd.DataFrame(val_metrics["predictions"]).to_csv(
            output_dir / f"val_predictions_epoch_{epoch}.csv",
            index=False,
        )
        
        val_metrics_for_json = dict(val_metrics)
        val_metrics_for_json.pop("predictions", None)
        
        with open(output_dir / f"val_metrics_epoch_{epoch}.json", "w") as f:
            json.dump(val_metrics_for_json, f, indent=2)

        epoch_threshold, epoch_fake_recall, epoch_specificity, selection_mode = (
            find_threshold_at_min_specificity_from_predictions(
                val_metrics["predictions"],
                min_specificity=args.selection_min_specificity,
            )
        )
        
        epoch_bal_threshold, epoch_bal_acc = find_best_threshold_from_predictions(
            val_metrics["predictions"]
        )
        
        print(f"val selected threshold: {epoch_threshold:.3f}")
        print(f"val selection mode:     {selection_mode}")
        print(f"val specificity:        {epoch_specificity:.4f}")
        print(f"val fake recall:        {epoch_fake_recall:.4f}")
        print(f"val balanced threshold: {epoch_bal_threshold:.3f}")
        print(f"val balanced acc:       {epoch_bal_acc:.4f}")
        
        scheduler.step()
        
        score = epoch_fake_recall
        
        if score > best_score:
            best_score = score
            best_threshold = epoch_threshold

            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_score=best_score,
                args=args,
            )

            with open(output_dir / "best_threshold.json", "w") as f:
                json.dump(
                    {
                        "best_epoch": epoch,
                        "best_score": best_score,
                        "best_threshold": best_threshold,
                        "selection_mode": selection_mode,
                        "selection_min_specificity": args.selection_min_specificity,
                        "best_val_specificity": epoch_specificity,
                        "best_val_fake_recall": epoch_fake_recall,
                        "balanced_threshold_this_epoch": epoch_bal_threshold,
                        "balanced_accuracy_this_epoch": epoch_bal_acc,
                    },
                    f,
                    indent=2,
                )

    load_checkpoint(best_path, model, device)

    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        split_name="test",
        threshold=best_threshold,
        segment_loss_weight=args.segment_loss_weight,
        topk_ratio=args.topk_ratio,
    )

    pd.DataFrame(test_metrics["predictions"]).to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    metrics_for_json = dict(test_metrics)
    metrics_for_json.pop("predictions", None)

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(metrics_for_json, f, indent=2)

    print_metrics(test_metrics)


if __name__ == "__main__":
    main()