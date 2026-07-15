import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import timm
from torch.utils.data import DataLoader
from tqdm import tqdm

import random
import numpy as np

# Import these from your training file.
from train_temporal_xception_1dconv_weighted_attention_mlp_static_and_diffs_improved import (
    FFPPVideoDataset,
    load_backbone_and_static_head_from_frame_checkpoint,
)


class XceptionFeatureExtractor(torch.nn.Module):
    def __init__(self, model_name="legacy_xception"):
        super().__init__()

        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )

        feature_dim = self.backbone.num_features
        self.static_head = torch.nn.Linear(feature_dim, 1)

    def forward(self, frames):
        """
        frames: [B, K, L, 3, H, W]
        """
        B, K, L, C, H, W = frames.shape

        x = frames.view(B * K * L, C, H, W)

        features = self.backbone(x)
        logits = self.static_head(features).squeeze(-1)

        features = features.view(B, K, L, -1)
        logits = logits.view(B, K, L)

        return features, logits


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-name", default="legacy_xception")
    parser.add_argument("--image-size", type=int, default=299)
    parser.add_argument("--use-face-crop", action="store_true")
    parser.add_argument("--face-margin", type=float, default=1.4)
    parser.add_argument("--min-face-size", type=int, default=40)
    parser.add_argument("--train-segments", type=int, default=32)
    parser.add_argument("--eval-segments", type=int, default=32)
    parser.add_argument("--temporal-window", type=int, default=5)
    parser.add_argument("--temporal-stride", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Which splits to precompute.",
    )
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metadata_csv)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = XceptionFeatureExtractor(args.model_name)
    load_backbone_and_static_head_from_frame_checkpoint(
        model=model,
        checkpoint_path=Path(args.checkpoint),
        device=device,
    )

    model = model.to(device)
    model.eval()

    rows = []

    for split in args.splits:
        split_df = df[df["split"] == split].reset_index(drop=True)

        num_segments = args.train_segments if split == "train" else args.eval_segments

        dataset = FFPPVideoDataset(
            split_df,
            num_segments=num_segments,
            image_size=args.image_size,
            mode="val" if split == "train" else split,
            hflip_prob=0.0,
            use_face_crop=args.use_face_crop,
            face_margin=args.face_margin,
            min_face_size=args.min_face_size,
            temporal_window=args.temporal_window,
            temporal_stride=args.temporal_stride,
        )

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        split_out = out_dir / split
        split_out.mkdir(parents=True, exist_ok=True)

        for batch_idx, batch in enumerate(tqdm(loader, desc=f"Extract {split}")):
            frames = batch["frames"].to(device, non_blocking=True)
            labels = batch["label"]
            methods = batch["method"]
            paths = batch["video_path"]
            group_ids = batch["group_id"]

            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                features, static_logits = model(frames)

            features = features.float().cpu()
            static_logits = static_logits.float().cpu()

            for i in range(features.shape[0]):
                save_path = split_out / f"{len(rows):07d}.pt"

                payload = {
                    "features": features[i],          # [K, L, D]
                    "static_logits": static_logits[i],# [K, L]
                    "label": int(labels[i].item()),
                    "method": str(methods[i]),
                    "video_path": str(paths[i]),
                    "group_id": str(group_ids[i]),
                    "split": split,
                }

                torch.save(payload, save_path)

                rows.append({
                    "feature_path": str(save_path),
                    "label": int(labels[i].item()),
                    "method": str(methods[i]),
                    "video_path": str(paths[i]),
                    "group_id": str(group_ids[i]),
                    "split": split,
                })

    index_path = out_dir / "features_index.csv"
    pd.DataFrame(rows).to_csv(index_path, index=False)

    print(f"Saved feature index to: {index_path}")
    
    config_path = out_dir / "feature_config.json"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    
    print(f"Saved feature config to: {config_path}")


if __name__ == "__main__":
    main()