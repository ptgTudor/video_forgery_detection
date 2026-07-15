from __future__ import annotations

import argparse
import json
import math
import random
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from torch.utils.checkpoint import checkpoint

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

FAKE_METHODS = [
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
]


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------
# Metadata creation
# ---------------------------------------------------------------------


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def is_auxiliary_path(path: Path) -> bool:
    lowered_parts = {part.lower() for part in path.parts}
    bad_parts = {
        "masks",
        "mask",
        "models",
        "model",
    }
    return bool(lowered_parts.intersection(bad_parts))


def iter_video_files(root: Path) -> List[Path]:
    if not root.exists():
        return []

    paths = []
    for path in root.rglob("*"):
        if is_video_file(path) and not is_auxiliary_path(path):
            paths.append(path)

    return sorted(paths)


def collect_sequence_videos(sequence_root: Path, compression: str) -> List[Path]:
    """
    Expected FaceForensics++ layout usually has:

        sequence_root / compression / videos / *.mp4

    For example:

        original_sequences/youtube/c23/videos/*.mp4
        manipulated_sequences/Deepfakes/c23/videos/*.mp4

    This function first tries that exact location. If missing, it falls back
    to recursive search under the compression directory.
    """
    preferred = sequence_root / compression / "videos"

    if preferred.exists():
        return iter_video_files(preferred)

    fallback = sequence_root / compression

    if fallback.exists():
        return iter_video_files(fallback)

    return []


def atomic_ids_from_stem(stem: str) -> List[str]:
    """
    FaceForensics++ manipulated videos are often named like:

        000_003.mp4

    In that case, this returns ["000", "003"].

    For simple originals like:

        000.mp4

    it returns ["000"].

    If no numeric ids are found, it falls back to splitting on common separators.
    """
    numeric_ids = re.findall(r"\d+", stem)

    if numeric_ids:
        return numeric_ids

    parts = [p for p in re.split(r"[_\-.]+", stem) if p]

    if parts:
        return parts

    return [stem]


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: str) -> str:
        self.add(x)

        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])

        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)

        if ra != rb:
            self.parent[rb] = ra


def assign_group_ids(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """
    group_id is used for leakage-safe train/val/test splitting.

    strategy = "connected":
        Conservative. If a manipulated file is 000_003.mp4, then 000 and 003
        are connected and kept in the same split.

    strategy = "first":
        Uses the first id from the filename.

    strategy = "last":
        Uses the last id from the filename.

    strategy = "stem":
        Uses the full filename stem.
    """
    df = df.copy()

    source_ids = []
    for stem in df["stem"].tolist():
        ids = atomic_ids_from_stem(stem)
        source_ids.append(ids)

    df["source_ids"] = ["|".join(ids) for ids in source_ids]

    if strategy == "stem":
        df["group_id"] = df["stem"]
        return df

    if strategy == "first":
        df["group_id"] = [ids[0] for ids in source_ids]
        return df

    if strategy == "last":
        df["group_id"] = [ids[-1] for ids in source_ids]
        return df

    if strategy != "connected":
        raise ValueError(f"Unknown group strategy: {strategy}")

    uf = UnionFind()

    for ids in source_ids:
        for x in ids:
            uf.add(x)

        for x in ids[1:]:
            uf.union(ids[0], x)

    group_ids = []
    for ids in source_ids:
        group_ids.append(uf.find(ids[0]))

    df["group_id"] = group_ids

    return df


def build_ffpp_metadata(
    data_root: Path,
    compression: str,
    group_strategy: str,
    fake_methods: Sequence[str] = FAKE_METHODS,
) -> pd.DataFrame:
    records = []

    original_root = data_root / "original_sequences"

    real_sources = [
        original_root / "youtube",
        # original_root / "actors",
    ]

    for real_source in real_sources:
        videos = collect_sequence_videos(real_source, compression)

        if not videos:
            warnings.warn(f"No real videos found under: {real_source / compression}")

        for path in videos:
            records.append(
                {
                    "video_path": str(path),
                    "label": 0,
                    "method": "real",
                    "domain": real_source.name,
                    "filename": path.name,
                    "stem": path.stem,
                }
            )

    manipulated_root = data_root / "manipulated_sequences"

    for method in fake_methods:
        method_root = manipulated_root / method
        videos = collect_sequence_videos(method_root, compression)

        if not videos:
            warnings.warn(f"No fake videos found for method {method} under: {method_root / compression}")

        for path in videos:
            records.append(
                {
                    "video_path": str(path),
                    "label": 1,
                    "method": method,
                    "domain": "manipulated",
                    "filename": path.name,
                    "stem": path.stem,
                }
            )

    if not records:
        raise RuntimeError(
            f"No videos found. Check --data-root and --compression. "
            f"Received data_root={data_root}, compression={compression}"
        )

    df = pd.DataFrame(records)
    df = assign_group_ids(df, strategy=group_strategy)

    return df


def collect_strings_from_json_object(obj) -> List[str]:
    strings = []

    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            strings.extend(collect_strings_from_json_object(item))
    elif isinstance(obj, dict):
        for value in obj.values():
            strings.extend(collect_strings_from_json_object(value))

    return strings


def assign_splits_from_ffpp_json(df: pd.DataFrame, split_json_dir: Path) -> pd.DataFrame:
    """
    Optional helper for official FF++-style splits.

    Expected files:

        train.json
        val.json
        test.json

    This function extracts every string id from each JSON file and assigns
    a video to a split if any of its source ids appears in that split.

    If one video appears to belong to multiple splits, it raises an error.
    """
    df = df.copy()

    split_to_ids: Dict[str, set] = {}

    for split in ["train", "val", "test"]:
        split_path = split_json_dir / f"{split}.json"

        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")

        with open(split_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ids = set(collect_strings_from_json_object(data))
        split_to_ids[split] = ids

    assigned_splits = []

    for _, row in df.iterrows():
        ids = str(row["source_ids"]).split("|")

        matching_splits = []
        for split, split_ids in split_to_ids.items():
            if any(x in split_ids for x in ids):
                matching_splits.append(split)

        if len(matching_splits) == 0:
            assigned_splits.append("unassigned")
        elif len(matching_splits) == 1:
            assigned_splits.append(matching_splits[0])
        else:
            raise RuntimeError(
                f"Video {row['video_path']} matches multiple splits: {matching_splits}. "
                f"Source ids: {ids}"
            )

    df["split"] = assigned_splits

    unassigned_count = int((df["split"] == "unassigned").sum())

    if unassigned_count > 0:
        warnings.warn(
            f"{unassigned_count} videos were not assigned by the provided split JSON files. "
            f"They will be removed from training/evaluation."
        )
        df = df[df["split"] != "unassigned"].reset_index(drop=True)

    return df


def split_by_group(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> pd.DataFrame:
    ratio_sum = train_ratio + val_ratio + test_ratio

    if not math.isclose(ratio_sum, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(
            f"Train/val/test ratios must sum to 1. "
            f"Received {train_ratio}, {val_ratio}, {test_ratio}."
        )

    df = df.copy()

    group_ids = sorted(df["group_id"].unique().tolist())

    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n = len(group_ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_groups = set(group_ids[:n_train])
    val_groups = set(group_ids[n_train : n_train + n_val])
    test_groups = set(group_ids[n_train + n_val :])

    def choose_split(group_id: str) -> str:
        if group_id in train_groups:
            return "train"
        if group_id in val_groups:
            return "val"
        if group_id in test_groups:
            return "test"
        raise RuntimeError(f"Unknown group id: {group_id}")

    df["split"] = df["group_id"].map(choose_split)

    return df


def summarize_metadata(df: pd.DataFrame) -> None:
    print("\nMetadata summary")
    print("=" * 80)

    print("\nCounts by split and label:")
    print(df.groupby(["split", "label"]).size())

    print("\nCounts by split and method:")
    print(df.groupby(["split", "method"]).size())

    print("\nUnique groups by split:")
    print(df.groupby("split")["group_id"].nunique())

    print("=" * 80)
    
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

# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------


class FFPPVideoDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        num_segments: int = 16,
        image_size: int = 299,
        mode: str = "train",
        hflip_prob: float = 0.0,
        use_face_crop: bool = False,
        face_margin: float = 1.4,
        min_face_size: int = 40,
        temporal_window: int = 5,
        temporal_stride: int = 1,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.num_segments = num_segments
        self.image_size = image_size
        self.mode = mode
        self.hflip_prob = hflip_prob
        self.use_face_crop = use_face_crop
        self.face_margin = face_margin
        self.min_face_size = min_face_size
        self.face_crop_failures = 0
        self.temporal_window = temporal_window
        self.temporal_stride = temporal_stride
        
        # Lazily initialized inside each DataLoader worker.
        # Avoid constructing CascadeClassifier in the parent process.
        self.face_cascade = None

        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unknown mode: {mode}")

    def __len__(self) -> int:
        return len(self.df)

    def _read_nearby_frame(
        self,
        cap: cv2.VideoCapture,
        target_idx: int,
        total_frames: int,
    ) -> Optional[np.ndarray]:
        offsets = [0, 1, -1, 2, -2, 5, -5, 10, -10]

        for offset in offsets:
            idx = int(np.clip(target_idx + offset, 0, total_frames - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()

            if ok and frame is not None:
                return frame

        return None
    
    def _get_face_cascade(self):
        """
        Lazily initialize OpenCV Haar face detector.
    
        This is simple and dependency-free. It is not the strongest detector,
        but it is useful as a first face-crop baseline.
        """
        if self.face_cascade is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
    
            if self.face_cascade.empty():
                raise RuntimeError(f"Could not load Haar cascade from: {cascade_path}")
    
        return self.face_cascade
    
    def _detect_largest_face_box(self, frame: np.ndarray):
        height, width = frame.shape[:2]
    
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detector = self._get_face_cascade()
    
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
    
        if len(faces) == 0:
            self.face_crop_failures += 1
            return None
    
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    
        cx = x + w / 2.0
        cy = y + h / 2.0
    
        crop_size = self.face_margin * max(w, h)
    
        x1 = int(round(cx - crop_size / 2.0))
        y1 = int(round(cy - crop_size / 2.0))
        x2 = int(round(cx + crop_size / 2.0))
        y2 = int(round(cy + crop_size / 2.0))
    
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)
    
        if x2 <= x1 or y2 <= y1:
            return None
    
        return x1, y1, x2, y2
    
    
    def _crop_with_box(self, frame: np.ndarray, box):
        if box is None:
            return frame
    
        x1, y1, x2, y2 = box
        height, width = frame.shape[:2]
    
        x1 = max(0, min(x1, width - 1))
        x2 = max(1, min(x2, width))
        y1 = max(0, min(y1, height - 1))
        y2 = max(1, min(y2, height))
    
        if x2 <= x1 or y2 <= y1:
            return frame
    
        return frame[y1:y2, x1:x2]
    
    def _preprocess_cropped_frame(
        self,
        frame: np.ndarray,
        do_flip: bool = False,
    ) -> torch.Tensor:
        if do_flip:
            frame = cv2.flip(frame, 1)
    
        frame = cv2.resize(
            frame,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA,
        )
    
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame.astype(np.float32) / 255.0
        frame = (frame - 0.5) / 0.5
    
        tensor = torch.from_numpy(frame).permute(2, 0, 1).contiguous()
        return tensor
    
    def _load_video_frame_windows(self, video_path: str) -> torch.Tensor:
        cap = cv2.VideoCapture(video_path)
    
        if cap.isOpened():
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
            if total_frames > 0:
                try:
                    center_indices = self._sample_center_indices(total_frames)
    
                    do_flip = (
                        self.mode == "train"
                        and self.hflip_prob > 0
                        and random.random() < self.hflip_prob
                    )
    
                    all_segments = []
    
                    for center_idx in center_indices:
                        center_frame = self._read_nearby_frame(
                            cap,
                            center_idx,
                            total_frames,
                        )
    
                        if center_frame is None:
                            center_frame = np.zeros(
                                (self.image_size, self.image_size, 3),
                                dtype=np.uint8,
                            )
    
                        if self.use_face_crop:
                            crop_box = self._detect_largest_face_box(center_frame)
                        else:
                            crop_box = None
    
                        win_indices = self._window_indices(center_idx, total_frames)
                        segment_frames = []
    
                        last_good_frame = center_frame.copy()
    
                        for idx in win_indices:
                            frame = self._read_nearby_frame(cap, idx, total_frames)
    
                            if frame is None:
                                frame = last_good_frame.copy()
                            else:
                                last_good_frame = frame.copy()
    
                            if self.use_face_crop:
                                frame = self._crop_with_box(frame, crop_box)
    
                            frame_tensor = self._preprocess_cropped_frame(
                                frame,
                                do_flip=do_flip,
                            )
    
                            segment_frames.append(frame_tensor)
    
                        segment_tensor = torch.stack(segment_frames, dim=0)
                        all_segments.append(segment_tensor)
    
                    cap.release()
                    return torch.stack(all_segments, dim=0)
    
                except Exception as e:
                    cap.release()
                    warnings.warn(
                        f"OpenCV failed while reading {video_path}. "
                        f"Falling back to PyAV. Original error: {e}"
                    )
                    return self._load_video_frame_windows_pyav(video_path)
    
        cap.release()
    
        # Fallback for videos OpenCV cannot open at all.
        return self._load_video_frame_windows_pyav(video_path)
    
    def _get_frame_from_decoded(
        self,
        decoded_frames: dict,
        target_idx: int,
        total_frames: int,
    ) -> Optional[np.ndarray]:
        offsets = [0, 1, -1, 2, -2, 5, -5, 10, -10]
    
        for offset in offsets:
            idx = int(np.clip(target_idx + offset, 0, total_frames - 1))
            if idx in decoded_frames:
                return decoded_frames[idx].copy()
    
        return None
    
    
    def _load_video_frame_windows_pyav(self, video_path: str) -> torch.Tensor:
        import av
    
        decoded_frames = []
    
        container = av.open(video_path)
        try:
            for frame in container.decode(video=0):
                decoded_frames.append(frame.to_ndarray(format="bgr24"))
        finally:
            container.close()
    
        if len(decoded_frames) == 0:
            raise RuntimeError(f"PyAV could not decode any frames from: {video_path}")
    
        total_frames = len(decoded_frames)
    
        center_indices = self._sample_center_indices(total_frames)
    
        do_flip = (
            self.mode == "train"
            and self.hflip_prob > 0
            and random.random() < self.hflip_prob
        )
    
        def get_decoded_frame(target_idx: int) -> np.ndarray:
            idx = int(np.clip(target_idx, 0, total_frames - 1))
            return decoded_frames[idx].copy()
    
        all_segments = []
    
        for center_idx in center_indices:
            center_frame = get_decoded_frame(center_idx)
    
            if self.use_face_crop:
                crop_box = self._detect_largest_face_box(center_frame)
            else:
                crop_box = None
    
            win_indices = self._window_indices(center_idx, total_frames)
            segment_frames = []
    
            for idx in win_indices:
                frame = get_decoded_frame(idx)
    
                if self.use_face_crop:
                    frame = self._crop_with_box(frame, crop_box)
    
                frame_tensor = self._preprocess_cropped_frame(
                    frame,
                    do_flip=do_flip,
                )
    
                segment_frames.append(frame_tensor)
    
            segment_tensor = torch.stack(segment_frames, dim=0)
            all_segments.append(segment_tensor)
    
        return torch.stack(all_segments, dim=0)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]

        video_path = row["video_path"]
        label = int(row["label"])
        method = str(row["method"])
        group_id = str(row["group_id"])

        frames = self._load_video_frame_windows(video_path)

        return {
            "frames": frames,  # [K, 3, H, W]
            "label": torch.tensor(label, dtype=torch.float32),
            "method": method,
            "video_path": video_path,
            "group_id": group_id,
        }
    
    def _sample_center_indices(self, total_frames: int) -> List[int]:
        if total_frames <= 0:
            raise RuntimeError("Video has zero frames according to OpenCV.")
    
        edges = np.linspace(0, total_frames, self.num_segments + 1, dtype=np.int64)
    
        centers = []
    
        for i in range(self.num_segments):
            start = int(edges[i])
            end = int(edges[i + 1])
    
            if end <= start:
                idx = min(start, total_frames - 1)
            else:
                if self.mode == "train":
                    idx = int(np.random.randint(start, end))
                else:
                    idx = int((start + end - 1) // 2)
    
            idx = int(np.clip(idx, 0, total_frames - 1))
            centers.append(idx)
    
        return centers

    
    def _window_indices(self, center_idx: int, total_frames: int) -> List[int]:
        if self.temporal_window % 2 == 0:
            raise ValueError("--temporal-window should be odd, e.g. 3, 5, 7")
    
        half = self.temporal_window // 2
    
        indices = []
        for offset in range(-half, half + 1):
            idx = center_idx + offset * self.temporal_stride
            idx = int(np.clip(idx, 0, total_frames - 1))
            indices.append(idx)
    
        return indices

# ---------------------------------------------------------------------
# Balanced batch sampler
# ---------------------------------------------------------------------


class BalancedVideoBatchSampler(Sampler[List[int]]):
    """
    Produces balanced video-level batches.

    Example with batch_size = 8:

        4 real videos
        4 fake videos

    Fake videos are sampled across the available manipulation methods.
    A single batch does not need to contain all five methods.

    One epoch is defined as roughly one pass over the real videos.
    Since there are usually 5x more fake videos than real videos, not every
    fake video is used in one epoch. Fake versions are rotated across epochs.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        batch_size: int,
        seed: int = 42,
        batches_per_epoch: Optional[int] = None,
    ) -> None:
        if batch_size % 2 != 0:
            raise ValueError("batch_size must be even for 50/50 real/fake batching.")

        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.real_per_batch = batch_size // 2
        self.fake_per_batch = batch_size // 2
        self.seed = seed
        self.epoch = 0

        self.real_indices = self.df.index[self.df["label"] == 0].tolist()
        fake_df = self.df[self.df["label"] == 1]

        if len(self.real_indices) == 0:
            raise ValueError("No real videos found in training split.")

        if len(fake_df) == 0:
            raise ValueError("No fake videos found in training split.")

        self.fake_by_method: Dict[str, List[int]] = defaultdict(list)

        for idx, row in fake_df.iterrows():
            self.fake_by_method[str(row["method"])].append(int(idx))

        self.fake_methods = sorted(self.fake_by_method.keys())

        if len(self.fake_methods) == 0:
            raise ValueError("No fake methods found in training split.")

        if batches_per_epoch is None:
            self.batches_per_epoch = math.ceil(len(self.real_indices) / self.real_per_batch)
        else:
            self.batches_per_epoch = int(batches_per_epoch)

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterable[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        real_pool = self.real_indices.copy()
        rng.shuffle(real_pool)
        real_ptr = 0

        method_cycle = self.fake_methods.copy()
        rng.shuffle(method_cycle)
        method_ptr = 0
        
        fake_pools = {}
        fake_ptrs = {}
        
        for method in self.fake_methods:
            pool = self.fake_by_method[method].copy()
            rng.shuffle(pool)
            fake_pools[method] = pool
            fake_ptrs[method] = 0
        
        def draw_fake(method):
            if fake_ptrs[method] >= len(fake_pools[method]):
                rng.shuffle(fake_pools[method])
                fake_ptrs[method] = 0
        
            idx = fake_pools[method][fake_ptrs[method]]
            fake_ptrs[method] += 1
            return idx

        for _ in range(self.batches_per_epoch):
            batch = []

            # Sample real videos.
            for _ in range(self.real_per_batch):
                if real_ptr >= len(real_pool):
                    rng.shuffle(real_pool)
                    real_ptr = 0

                batch.append(real_pool[real_ptr])
                real_ptr += 1

            # Sample fake videos, rotating through fake methods.
            for _ in range(self.fake_per_batch):
                if method_ptr >= len(method_cycle):
                    rng.shuffle(method_cycle)
                    method_ptr = 0

                method = method_cycle[method_ptr]
                method_ptr += 1

                fake_idx = draw_fake(method)
                batch.append(fake_idx)

            rng.shuffle(batch)

            yield batch


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
    
class MLPHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionSegmentAggregator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.score_net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, segment_features: torch.Tensor):
        """
        segment_features: [B, K, D]

        returns:
            video_feature: [B, D]
            attention_weights: [B, K]
        """
        scores = self.score_net(segment_features).squeeze(-1)  # [B, K]
        weights = torch.softmax(scores, dim=1)                 # [B, K]

        video_feature = (
            segment_features * weights.unsqueeze(-1)
        ).sum(dim=1)                                           # [B, D]

        return video_feature, weights

class XceptionTemporalConvClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = "legacy_xception",
        pretrained: bool = True,
        temporal_hidden_dim: int = 512,
        temporal_dropout: float = 0.2,
        attention_hidden_dim: int = 128,
        mlp_hidden_dim: int = 256,
        use_feature_diffs: bool = False,
        backbone_checkpoint: bool = False,
        backbone_chunk_size: int = 8,
    ) -> None:
        super().__init__()
        
        self.backbone_checkpoint = backbone_checkpoint
        self.backbone_chunk_size = backbone_chunk_size

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        feature_dim = self.backbone.num_features
        
        self.use_feature_diffs = use_feature_diffs
        temporal_input_dim = feature_dim * 2 if use_feature_diffs else feature_dim

        # static classifier on individual Xception features
        self.static_head = nn.Linear(feature_dim, 1)

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(temporal_input_dim, temporal_hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(temporal_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(temporal_dropout),

            nn.Conv1d(temporal_hidden_dim, temporal_hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(temporal_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(temporal_dropout),
        )

        # auxiliary segment classifier
        self.temporal_delta_head = MLPHead(
            input_dim=temporal_hidden_dim,
            hidden_dim=mlp_hidden_dim,
            dropout=temporal_dropout,
        )

        # learned video-level aggregation
        self.attention_aggregator = AttentionSegmentAggregator(
            input_dim=temporal_hidden_dim,
            hidden_dim=attention_hidden_dim,
            dropout=temporal_dropout,
        )

        # learnable strength of temporal correction;
        # sigmoid(-2) is around 0.12, so the model starts close as a small correction
        # then will adjust based on validation performance
        self.temporal_mix = nn.Parameter(torch.tensor(-2.0))
        self.attention_mix = nn.Parameter(torch.tensor(-2.0))

    def forward(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Input:
            frames: [B, K, L, 3, H, W]

        Returns:
            frame_logits: [B, K, L]
            segment_logits: [B, K]
            video_logits: [B]
            attention_weights: [B, K]
        """
        if frames.ndim != 6:
            raise ValueError(
                f"Expected [B, K, L, 3, H, W], not {tuple(frames.shape)}"
            )

        B, K, L, C, H, W = frames.shape

        x = frames.reshape(B * K * L, C, H, W)
        
        feature_chunks = []
        
        for x_chunk in x.split(self.backbone_chunk_size, dim=0):
            if self.backbone_checkpoint and self.training:
                feature_chunk = checkpoint(
                    self.backbone,
                    x_chunk,
                    use_reentrant=False,
                )
            else:
                feature_chunk = self.backbone(x_chunk)
        
            feature_chunks.append(feature_chunk)
        
        features = torch.cat(feature_chunks, dim=0)

        D = features.shape[-1]

        # features_seq = features.view(B, K, L, D)
        
        # static logits for every frame
        frame_logits = self.static_head(features).squeeze(-1)
        frame_logits = frame_logits.view(B, K, L)
        
        # center frame static logit for each segment
        center_idx = L // 2
        static_segment_logits = frame_logits[:, :, center_idx] # [B, K]
        
        seq_features = features.view(B * K, L, D) # [B*K, L, D]
        
        if self.use_feature_diffs:
            diff_features = torch.zeros_like(seq_features)
        
            if L > 1:
                diff_features[:, 1:, :] = seq_features[:, 1:, :] - seq_features[:, :-1, :]
                diff_features[:, 0, :] = diff_features[:, 1, :]
        
            seq_features = torch.cat(
                [seq_features, diff_features],
                dim=-1,
            ) # [B*K, L, 2D]
        
        seq_features = seq_features.transpose(1, 2) # [B*K, D or 2D, L]
        
        temporal_features = self.temporal_conv(seq_features) # [B*K, Hdim, L]

        # one temporal feature vector per segment
        pooled_temporal = temporal_features.mean(dim=-1) # [B*K, Hdim]

        temporal_delta_logits = self.temporal_delta_head(pooled_temporal).squeeze(-1)
        temporal_delta_logits = temporal_delta_logits.view(B, K)
        
        temporal_alpha = torch.sigmoid(self.temporal_mix)
        
        segment_logits = static_segment_logits + temporal_alpha * temporal_delta_logits

        segment_features = pooled_temporal.view(B, K, -1) # [B, K, Hdim]

        _, attention_weights = self.attention_aggregator(
            segment_features
        )
        
        attn_video_logits = (
            segment_logits * attention_weights
        ).sum(dim=1) # [B]
        
        mean_video_logits = segment_logits.mean(dim=1) # [B]
        
        mix = torch.sigmoid(self.attention_mix)
        
        video_logits = (
            (1.0 - mix) * mean_video_logits
            + mix * attn_video_logits
        )
        
        return {
            "frame_logits": frame_logits,
            "segment_logits": segment_logits,
            "video_logits": video_logits,
            "attention_weights": attention_weights,
            "attention_mix": mix.detach(),
            "temporal_mix": temporal_alpha.detach(),
        }
# ---------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------

def mil_segment_loss_each(
    segment_logits: torch.Tensor,
    labels: torch.Tensor,
    topk_ratio: float = 0.5,
) -> torch.Tensor:
    """
    Returns per-video MIL segment loss: [B]

    Real videos:
        all segments should be real.

    Fake videos:
        only top-k most suspicious segments are forced fake.
    """
    # Force loss computation to float32, even under AMP.
    # This avoids Half/Float assignment issues and is numerically safer.
    segment_logits = segment_logits.float()
    labels = labels.float()

    B, K = segment_logits.shape

    loss_each = torch.zeros(
        B,
        device=segment_logits.device,
        dtype=torch.float32,
    )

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

def freeze_batchnorm(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(
            m,
            (
                nn.BatchNorm1d,
                nn.BatchNorm2d,
                nn.BatchNorm3d,
                nn.SyncBatchNorm,
            ),
        ):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: GradScaler,
    use_amp: bool,
    grad_clip_norm: float,
    epoch: int,
    frame_loss_weight: float,
    segment_loss_weight: float,
    pooling: str = "mean",
    topk_ratio: float = 0.25,
    freeze_bn: bool = False,
) -> float:
    model.train()
    
    if freeze_bn:
        freeze_batchnorm(model.backbone)
    
    criterion_none = nn.BCEWithLogitsLoss(reduction="none")

    total_loss = 0.0
    total_videos = 0

    pbar = tqdm(loader, desc=f"Train epoch {epoch}", leave=False)

    for batch in pbar:
        frames = batch["frames"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            outputs = model(frames)
            
            frame_logits = outputs["frame_logits"]       # [B, K, L]
            segment_logits = outputs["segment_logits"]   # [B, K]
            
            frame_targets = labels[:, None, None].expand_as(frame_logits)
            segment_targets = labels[:, None].expand_as(segment_logits)
            
            # Frame-level loss per video: [B]
            loss_frame_each = criterion_none(frame_logits, frame_targets).mean(dim=(1, 2))
            
            # loss_segment_each = criterion_none(segment_logits, segment_targets).mean(dim=1)       
            loss_segment_each = mil_segment_loss_each(
                segment_logits=segment_logits,
                labels=labels,
                topk_ratio=topk_ratio,
            )
            
            # Video-level loss per video: [B]
            if pooling == "attention":
                video_logits = outputs["video_logits"]
            else:
                video_logits = aggregate_frame_logits(
                    segment_logits,
                    pooling=pooling,
                    topk_ratio=topk_ratio,
                )
            
            loss_video_each = criterion_none(video_logits, labels)
            
            # Method-aware weights: [B]
            weights = torch.ones_like(labels)
            
            for i, method in enumerate(batch["method"]):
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
                    # real videos
                    weights[i] = 1.0
            
            loss_video = (loss_video_each * weights).mean()
            loss_segment = (loss_segment_each * weights).mean()
            loss_frame = (loss_frame_each * weights).mean()
            
            loss = (
                loss_video
                + segment_loss_weight * loss_segment
                + frame_loss_weight * loss_frame
            )
            
        scaler.scale(loss).backward()

        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()

        batch_size = frames.size(0)

        total_loss += float(loss.item()) * batch_size
        total_videos += batch_size

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_videos, 1)

def aggregate_frame_logits(
    frame_logits: torch.Tensor,
    pooling: str = "mean",
    topk_ratio: float = 0.25,
) -> torch.Tensor:
    if pooling == "mean":
        return frame_logits.mean(dim=1)

    if pooling == "topk":
        k_top = max(1, int(frame_logits.shape[1] * topk_ratio))
        return frame_logits.topk(k_top, dim=1).values.mean(dim=1)

    if pooling == "max":
        return frame_logits.max(dim=1).values

    raise ValueError(f"Unknown pooling mode: {pooling}")

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    split_name: str,
    threshold: float = 0.5,
    frame_loss_weight: float = 0.5,
    pooling: str = "mean",
    topk_ratio: float = 0.25,
    segment_loss_weight: float = 0.2,
) -> Dict:
    model.eval()

    total_loss = 0.0
    total_videos = 0

    all_labels = []
    all_probs = []
    all_methods = []
    all_paths = []
    
    prediction_rows = []

    pbar = tqdm(loader, desc=f"Eval {split_name}", leave=False)

    for batch in pbar:
        frames = batch["frames"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            outputs = model(frames)
        
            frame_logits = outputs["frame_logits"]       # [B, K, L]
            segment_logits = outputs["segment_logits"]   # [B, K]
            attn_weights = outputs.get("attention_weights", None)
            attn_mix = outputs.get("attention_mix", None)
            temporal_mix = outputs.get("temporal_mix", None)
            
            frame_targets = labels[:, None, None].expand_as(frame_logits)
            segment_targets = labels[:, None].expand_as(segment_logits)
        
            loss_frame = criterion(frame_logits, frame_targets)
            loss_segment_each = mil_segment_loss_each(
                segment_logits=segment_logits,
                labels=labels,
                topk_ratio=topk_ratio,
            )
            
            loss_segment = loss_segment_each.mean()
        
            if pooling == "attention":
                video_logits = outputs["video_logits"]
            else:
                video_logits = aggregate_frame_logits(
                    segment_logits,
                    pooling=pooling,
                    topk_ratio=topk_ratio,
                )
        
            loss_video = criterion(video_logits, labels)
        
            loss = (
                loss_video
                + segment_loss_weight * loss_segment
                + frame_loss_weight * loss_frame
            )
        
            video_probs = torch.sigmoid(video_logits)
            batch_labels = labels.detach().cpu().numpy().astype(int)
            batch_probs = video_probs.detach().cpu().numpy()
            batch_paths = list(batch["video_path"])
            batch_methods = list(batch["method"])
            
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

        batch_size = frames.size(0)

        total_loss += float(loss.item()) * batch_size
        total_videos += batch_size

        all_labels.extend(labels.detach().cpu().numpy().astype(int).tolist())
        all_probs.extend(video_probs.detach().cpu().numpy().tolist())
        all_methods.extend(list(batch["method"]))
        all_paths.extend(list(batch["video_path"]))

    labels_np = np.asarray(all_labels, dtype=np.int64)
    probs_np = np.asarray(all_probs, dtype=np.float32)
    preds_np = (probs_np >= threshold).astype(np.int64)
    methods_np = np.asarray(all_methods)

    accuracy = float((preds_np == labels_np).mean()) if len(labels_np) else float("nan")

    auc = None
    if roc_auc_score is not None and len(np.unique(labels_np)) == 2:
        auc = float(roc_auc_score(labels_np, probs_np))

    real_mask = labels_np == 0
    fake_mask = labels_np == 1

    real_accuracy = (
        float((preds_np[real_mask] == labels_np[real_mask]).mean())
        if real_mask.any()
        else None
    )

    fake_recall = (
        float((preds_np[fake_mask] == 1).mean())
        if fake_mask.any()
        else None
    )

    per_method_recall = {}

    for method in sorted(set(all_methods)):
        if method == "real":
            continue

        mask = methods_np == method

        if mask.any():
            per_method_recall[method] = float((preds_np[mask] == 1).mean())

    metrics = {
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

    return metrics


def print_metrics(metrics: Dict) -> None:
    print(f"\n{metrics['split']} metrics")
    print("-" * 80)
    print(f"loss:          {metrics['loss']:.4f}")
    print(f"accuracy:      {metrics['accuracy']:.4f}")

    if metrics["auc"] is not None:
        print(f"AUROC:         {metrics['auc']:.4f}")
    else:
        print("AUROC:         unavailable")

    if metrics["real_accuracy"] is not None:
        print(f"real accuracy: {metrics['real_accuracy']:.4f}")

    if metrics["fake_recall"] is not None:
        print(f"fake recall:   {metrics['fake_recall']:.4f}")

    if metrics["per_method_recall"]:
        print("\nPer-method fake recall:")
        for method, recall in metrics["per_method_recall"].items():
            print(f"  {method:20s}: {recall:.4f}")

    print("-" * 80)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_score: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_score": best_score,
        "args": vars(args),
    }

    torch.save(payload, path)


def load_model_checkpoint(model: nn.Module, path: Path, device: torch.device) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    
def load_temporal_branch_from_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> None:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload

    target_state = model.state_dict()

    temporal_prefixes = (
        "temporal_conv.",
        "temporal_delta_head.",
        "attention_aggregator.",
        "temporal_mix",
        "attention_mix",
    )

    compatible = {}
    skipped = []

    for key, value in state.items():
        clean_key = key.replace("module.", "")

        if not clean_key.startswith(temporal_prefixes):
            skipped.append(clean_key)
            continue

        if clean_key in target_state and target_state[clean_key].shape == value.shape:
            compatible[clean_key] = value
        else:
            skipped.append(clean_key)

    missing, unexpected = model.load_state_dict(compatible, strict=False)

    print(f"Loaded temporal branch from: {checkpoint_path}")
    print(f"Temporal keys loaded: {len(compatible)}")
    print(f"Skipped keys: {len(skipped)}")
    print(f"Missing keys after partial load: {len(missing)}")
    print(f"Unexpected keys after partial load: {len(unexpected)}")
    
def load_backbone_and_static_head_from_frame_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint["model"]

    backbone_state = {}

    for key, value in state.items():
        if not key.startswith("backbone."):
            continue

        new_key = key.replace("backbone.", "", 1)

        # Skip final classifier for backbone loading.
        if any(part in new_key.lower() for part in ["classifier", "fc", "last_linear"]):
            continue

        backbone_state[new_key] = value

    missing, unexpected = model.backbone.load_state_dict(backbone_state, strict=False)

    print("Loaded backbone from frame checkpoint.")
    print(f"Missing backbone keys: {len(missing)}")
    print(f"Unexpected backbone keys: {len(unexpected)}")

    # Try to find old classifier weights with shape [1, D].
    static_weight = None
    static_bias = None

    for key, value in state.items():
        if value.ndim == 2 and value.shape == model.static_head.weight.shape:
            if any(part in key.lower() for part in ["classifier", "fc", "last_linear"]):
                static_weight = value
                print(f"Found static head weight: {key}")

        if value.ndim == 1 and value.shape == model.static_head.bias.shape:
            if any(part in key.lower() for part in ["classifier", "fc", "last_linear"]):
                static_bias = value
                print(f"Found static head bias: {key}")

    if static_weight is not None:
        model.static_head.weight.data.copy_(static_weight)

    if static_bias is not None:
        model.static_head.bias.data.copy_(static_bias)

    if static_weight is None:
        print("Warning: could not find compatible old static classifier weight.")
        
def build_finetune_optimizer(model: nn.Module, args: argparse.Namespace):
    backbone_params = []
    static_head_params = []
    temporal_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("backbone."):
            backbone_params.append(param)
        elif name.startswith("static_head."):
            static_head_params.append(param)
        else:
            temporal_params.append(param)

    print("\nFine-tuning optimizer groups")
    print("=" * 80)
    print(f"backbone params:    {sum(p.numel() for p in backbone_params):,}, lr={args.backbone_lr}")
    print(f"static head params: {sum(p.numel() for p in static_head_params):,}, lr={args.static_head_lr}")
    print(f"temporal params:    {sum(p.numel() for p in temporal_params):,}, lr={args.head_lr}")
    print("=" * 80)

    param_groups = []

    if backbone_params:
        param_groups.append(
            {
                "params": backbone_params,
                "lr": args.backbone_lr,
            }
        )

    if static_head_params:
        param_groups.append(
            {
                "params": static_head_params,
                "lr": args.static_head_lr,
            }
        )

    if temporal_params:
        param_groups.append(
            {
                "params": temporal_params,
                "lr": args.head_lr,
            }
        )

    return torch.optim.AdamW(
        param_groups,
        weight_decay=args.weight_decay,
    )

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FaceForensics++ Xception frame-level binary baseline."
    )

    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Path to the FaceForensics++ dataset root.",
    )

    parser.add_argument(
        "--compression",
        type=str,
        default="c40",
        choices=["c0", "c23", "c40"],
        help="FaceForensics++ compression level.",
    )

    parser.add_argument(
        "--metadata-csv",
        type=str,
        default=None,
        help="Optional existing metadata CSV.",
    )

    parser.add_argument(
        "--metadata-out",
        type=str,
        default=None,
        help="Where to save generated metadata CSV. Defaults to output-dir/metadata.csv.",
    )

    parser.add_argument(
        "--rebuild-metadata",
        action="store_true",
        help="Ignore --metadata-csv and rebuild metadata from folders.",
    )

    parser.add_argument(
        "--split-json-dir",
        type=str,
        default=None,
        help=(
            "Optional directory with official train.json, val.json, test.json. "
            "If not provided, the script creates a grouped random split."
        ),
    )

    parser.add_argument(
        "--group-strategy",
        type=str,
        default="connected",
        choices=["connected", "first", "last", "stem"],
        help=(
            "How to group videos for random train/val/test split. "
            "Use connected for conservative leakage prevention."
        ),
    )

    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    parser.add_argument("--num-segments", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=299)
    parser.add_argument("--hflip-prob", type=float, default=0.0)
    
    parser.add_argument(
        "--use-face-crop",
        action="store_true",
        help="Detect and crop the largest face before resizing.",
    )
    
    parser.add_argument(
        "--face-margin",
        type=float,
        default=1.4,
        help="Face crop expansion factor around detected face box.",
    )
    
    parser.add_argument(
        "--min-face-size",
        type=int,
        default=40,
        help="Minimum face size for OpenCV face detector.",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="legacy_xception",
        help=(
            "timm model name. For classic Xception use legacy_xception. "
            "Alternative: xception41.tf_in1k if available in your timm version."
        ),
    )

    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights.",
    )

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--batches-per-epoch", type=int, default=None)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--train-segments", type=int, default=16)
    parser.add_argument("--eval-segments", type=int, default=32)
    
    parser.add_argument("--frame-loss-weight", type=float, default=0.0)
    
    parser.add_argument("--eval-only", action="store_true")

    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use mixed precision on CUDA.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Video-level sigmoid threshold used for accuracy/recall reporting.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/ffpp_xception_baseline",
    )
    
    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "topk", "max", "attention"]
    )
    
    parser.add_argument(
        "--topk-ratio",
        type=float,
        default=0.25,
    )
    
    parser.add_argument("--temporal-window", type=int, default=5)
    parser.add_argument("--temporal-stride", type=int, default=1)
    parser.add_argument("--segment-loss-weight", type=float, default=0.1)
    parser.add_argument("--temporal-hidden-dim", type=int, default=512)
    parser.add_argument("--temporal-dropout", type=float, default=0.2)
    
    parser.add_argument(
        "--use-feature-diffs",
        action="store_true",
        help="Concatenate adjacent temporal feature differences before the 1D conv.",
    )
    
    parser.add_argument("--init-frame-checkpoint", type=str, default=None)
    parser.add_argument("--freeze-backbone", action="store_true")
    
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--mlp-hidden-dim", type=int, default=256)
    
    parser.add_argument("--backbone-lr", type=float, default=1e-6)
    parser.add_argument("--static-head-lr", type=float, default=1e-6)
    parser.add_argument("--head-lr", type=float, default=1e-5)

    parser.add_argument(
        "--init-temporal-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint from the frozen static+diff temporal run; loads only temporal branch weights.",
    )
    
    parser.add_argument("--freeze-bn", action="store_true")
    
    parser.add_argument("--backbone-checkpoint", action="store_true")
    parser.add_argument("--backbone-chunk-size", type=int, default=8)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_root)

    if args.metadata_out is None:
        metadata_out = output_dir / "metadata.csv"
    else:
        metadata_out = Path(args.metadata_out)

    # -------------------------------------------------------------
    # Build/load metadata
    # -------------------------------------------------------------

    if args.metadata_csv is not None and not args.rebuild_metadata:
        metadata_path = Path(args.metadata_csv)

        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

        df = pd.read_csv(metadata_path)

        required_columns = {
            "video_path",
            "label",
            "method",
            "stem",
            "source_ids",
            "group_id",
        }

        missing = required_columns.difference(df.columns)

        if missing:
            raise ValueError(f"Metadata CSV missing required columns: {missing}")

    else:
        df = build_ffpp_metadata(
            data_root=data_root,
            compression=args.compression,
            group_strategy=args.group_strategy,
        )

    if args.split_json_dir is not None:
        df = assign_splits_from_ffpp_json(df, Path(args.split_json_dir))
    elif "split" not in df.columns:
        df = split_by_group(
            df,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

    df.to_csv(metadata_out, index=False)
    print(f"\nSaved metadata to: {metadata_out}")

    summarize_metadata(df)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if len(train_df) == 0:
        raise RuntimeError("Training split is empty.")

    if len(val_df) == 0:
        warnings.warn("Validation split is empty.")

    if len(test_df) == 0:
        warnings.warn("Test split is empty.")

    # -------------------------------------------------------------
    # Datasets/loaders
    # -------------------------------------------------------------

    train_dataset = FFPPVideoDataset(
        train_df,
        num_segments=args.train_segments,
        image_size=args.image_size,
        mode="train",
        hflip_prob=args.hflip_prob,
        use_face_crop=args.use_face_crop,
        face_margin=args.face_margin,
        min_face_size=args.min_face_size,
        temporal_window=args.temporal_window,
        temporal_stride=args.temporal_stride,
    )

    val_dataset = FFPPVideoDataset(
        val_df,
        num_segments=args.eval_segments,
        image_size=args.image_size,
        mode="val",
        hflip_prob=0.0,
        use_face_crop=args.use_face_crop,
        face_margin=args.face_margin,
        min_face_size=args.min_face_size,
        temporal_window=args.temporal_window,
        temporal_stride=args.temporal_stride,
    )

    test_dataset = FFPPVideoDataset(
        test_df,
        num_segments=args.eval_segments,
        image_size=args.image_size,
        mode="test",
        hflip_prob=0.0,
        use_face_crop=args.use_face_crop,
        face_margin=args.face_margin,
        min_face_size=args.min_face_size,
        temporal_window=args.temporal_window,
        temporal_stride=args.temporal_stride,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    
    if args.batch_size % 2 == 0:
        train_sampler = BalancedVideoBatchSampler(
            train_df,
            batch_size=args.batch_size,
            seed=args.seed,
            batches_per_epoch=args.batches_per_epoch,
        )
    
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=args.num_workers > 0,
        )
    else:
        print(
            "Warning: odd batch size, balanced batching disabled. "
            "Use --batch-size 2 if memory allows."
        )
    
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=args.num_workers > 0,
        )

    eval_batch_size = args.eval_batch_size or args.batch_size

    val_loader = None
    if len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=args.num_workers > 0,
        )

    test_loader = None
    if len(test_dataset) > 0:
        test_loader = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=args.num_workers > 0,
        )

    # -------------------------------------------------------------
    # Model/optimizer/loss
    # -------------------------------------------------------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    print(f"\nUsing device: {device}")
    print(f"AMP enabled: {use_amp}")

    model = XceptionTemporalConvClassifier(
        model_name=args.model_name,
        pretrained=not args.no_pretrained,
        temporal_hidden_dim=args.temporal_hidden_dim,
        temporal_dropout=args.temporal_dropout,
        attention_hidden_dim=args.attention_hidden_dim,
        mlp_hidden_dim=args.mlp_hidden_dim,
        use_feature_diffs=args.use_feature_diffs,
        backbone_checkpoint=args.backbone_checkpoint,
        backbone_chunk_size=args.backbone_chunk_size,
    )
    
    if args.init_frame_checkpoint is not None:
        load_backbone_and_static_head_from_frame_checkpoint(
            model=model,
            checkpoint_path=Path(args.init_frame_checkpoint),
            device=device,
        )
    
    if args.init_temporal_checkpoint is not None:
        load_temporal_branch_from_checkpoint(
            model=model,
            checkpoint_path=Path(args.init_temporal_checkpoint),
            device=device,
        )
    
    if args.freeze_bn:
        freeze_batchnorm(model.backbone)
        print("Backbone BatchNorm layers frozen.")
    
    if args.freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False
        
        for param in model.static_head.parameters():
            param.requires_grad = False
            
        print("Backbone and static head frozen. Training only temporal/attention layers.")

    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = build_finetune_optimizer(model, args)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    scaler = GradScaler(enabled=use_amp)

    best_score = -float("inf")
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    
    if args.eval_only:
        print("\nRunning evaluation only.")
    
        load_model_checkpoint(model, best_path, device)
    
        threshold_path = output_dir / "best_threshold.json"
        with open(threshold_path, "r") as f:
            data = json.load(f)
    
        best_threshold = data["best_threshold"]
        print(f"Using saved best threshold: {best_threshold:.4f}")
    
        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            use_amp=False,
            split_name="test",
            threshold=best_threshold,
            frame_loss_weight=args.frame_loss_weight,
            segment_loss_weight=args.segment_loss_weight,
            pooling=args.pooling,
            topk_ratio=args.topk_ratio,
        )
    
        test_pred_path = output_dir / "test_predictions.csv"
        pd.DataFrame(test_metrics["predictions"]).to_csv(test_pred_path, index=False)
    
        test_metrics_for_json = dict(test_metrics)
        test_metrics_for_json.pop("predictions", None)
    
        metrics_path = output_dir / "test_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(test_metrics_for_json, f, indent=2)
    
        print_metrics(test_metrics)
        print(f"Saved test predictions to: {test_pred_path}")
        print(f"Saved test metrics to: {metrics_path}")
    
        return

    # -------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------

    best_score = -float("inf")
    best_threshold = 0.5
    best_bal_acc = -float("inf")
    best_epoch = -1
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            grad_clip_norm=args.grad_clip_norm,
            epoch=epoch,
            frame_loss_weight=args.frame_loss_weight,
            segment_loss_weight=args.segment_loss_weight,
            pooling=args.pooling,
            topk_ratio=args.topk_ratio,
            freeze_bn=args.freeze_bn,
        )

        print(f"train loss: {train_loss:.4f}")

        val_metrics = None

        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=False,
                split_name="val",
                threshold=args.threshold,
                frame_loss_weight=args.frame_loss_weight,
                segment_loss_weight=args.segment_loss_weight,
                pooling=args.pooling,
                topk_ratio=args.topk_ratio,
            )
    
            epoch_threshold, epoch_bal_acc = find_best_threshold_from_predictions(
                val_metrics["predictions"]
            )
            
            val_metrics_for_json = dict(val_metrics)
            val_metrics_for_json.pop("predictions", None)
            
            with open(output_dir / f"val_metrics_epoch_{epoch}.json", "w") as f:
                json.dump(val_metrics_for_json, f, indent=2)
            
            pd.DataFrame(val_metrics["predictions"]).to_csv(
                output_dir / f"val_predictions_epoch_{epoch}.csv",
                index=False,
            )
    
            # Choose what you actually want to optimize.
            score = epoch_bal_acc
    
            print(f"val best threshold: {epoch_threshold:.3f}")
            print(f"val balanced acc at best threshold: {epoch_bal_acc:.4f}")
    
        else:
            score = -train_loss
            epoch_threshold = 0.5
            epoch_bal_acc = float("nan")
            
        scheduler.step()
    
        if score > best_score:
            best_score = score
            best_threshold = epoch_threshold
            best_bal_acc = epoch_bal_acc
            best_epoch = epoch
    
            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_score=best_score,
                args=args,
            )
    
            with open(output_dir / "best_threshold.json", "w") as f:
                json.dump(
                    {
                        "best_epoch": best_epoch,
                        "best_score": best_score,
                        "best_threshold": best_threshold,
                        "best_balanced_accuracy": best_bal_acc,
                    },
                    f,
                    indent=2,
                )

    # -------------------------------------------------------------
    # Final test evaluation
    # -------------------------------------------------------------

    if test_loader is not None and best_path.exists():
        print("\nLoading best checkpoint for test evaluation.")
        load_model_checkpoint(model, best_path, device)
    
        # Load correct threshold from file
        threshold_path = output_dir / "best_threshold.json"
    
        with open(threshold_path, "r") as f:
            data = json.load(f)
    
        best_threshold = data["best_threshold"]
    
        print(f"Using saved best threshold: {best_threshold:.4f}")
    
        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            use_amp=False,
            split_name="test",
            threshold=best_threshold,
            frame_loss_weight=args.frame_loss_weight,
            segment_loss_weight=args.segment_loss_weight,
            pooling=args.pooling,
            topk_ratio=args.topk_ratio,
        )
    
        test_pred_path = output_dir / "test_predictions.csv"
        pd.DataFrame(test_metrics["predictions"]).to_csv(test_pred_path, index=False)
    
        print_metrics(test_metrics)

        metrics_path = output_dir / "test_metrics.json"
        
        test_metrics_for_json = dict(test_metrics)
        test_metrics_for_json.pop("predictions", None)

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(test_metrics_for_json, f, indent=2)

        print(f"Saved test metrics to: {metrics_path}")


if __name__ == "__main__":
    main()