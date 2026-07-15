import torch
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
from pathlib import Path
from torchvision.io import read_video
import csv
import argparse
import gc
from tqdm import tqdm
import random

def make_block_indexers(
        H: int, W: int,
        block: int,
        stride: int,
        p: int,
        device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], int]:
    """
    Returns:
        t1_index - index of the top left pixel of each block in the padded frame,
        pix_off - offset for pixels inside a block in padded indexing,
        grid_hw - (H_out, W_out),
        W_pad - padded width.
    """
    
    # compute the number of blocks
    H_out = (H - block) // stride + 1
    W_out = (W - block) // stride + 1
    
    # build the list of top left coordinates
    ys = torch.arange(H_out, device=device) * stride
    xs = torch.arange(W_out, device=device) * stride
    gy, gx = torch.meshgrid(ys, xs, indexing="ij") # [H_out, W_out] pairs
    
    W_pad = W + 2 * p
    
    # top left coordinates in the padded frame
    tl_y = gy + p
    tl_x = gx + p
    tl_idx = (tl_y * W_pad + tl_x).reshape(-1).long() # flattening to a linear index (number of blocks [H_out*W_out])
    
    # pixel offsets inside a block in padded indexing
    uy = torch.arange(block, device=device)
    ux = torch.arange(block, device=device)
    oy, ox = torch.meshgrid(uy, ux, indexing="ij")
    pix_off = (oy * W_pad + ox).reshape(-1).long() # flattening to block size squared (block_size^2)
    
    return tl_idx, pix_off, (H_out, W_out), W_pad

def gather_blocks_from_padded(
        frame_pad: torch.Tensor,
        tl_idx: torch.Tensor,
        pix_off: torch.Tensor) -> torch.Tensor:
    
    B = frame_pad.shape[0] # batch size
    flat = frame_pad.view(B, -1) # flatten each padded frame to [B, H_pad*W_pad]
    
    idx = tl_idx[None, :, None] + pix_off[None, None, :] # build indices of size [1, number_of_blocks, block_size^2]
    idx = idx.expand(B, -1, -1).reshape(B, -1) # expand to [B, number_of_blocks*block_size^2]
    
    vals = flat.gather(dim=1, index=idx).reshape(B, tl_idx.numel(), pix_off.numel()) # reshape to [B, number_of_blocks, block_size^2]
    return vals

def sad_cost_for_displacement(
        ref_blocks: torch.Tensor, 
        tgt_flat: torch.Tensor,
        tl_idx: torch.Tensor,
        pix_off: torch.Tensor,
        dy: torch.Tensor,
        dx: torch.Tensor,
        W_pad: int) -> torch.Tensor:
    """
    Computes per-block MAD/SAD cost for a per-block integer displacement (dy, dx).
    """
    
    B, Nblk, Bsz2 = ref_blocks.shape # get the shape
    delta = (dy.long() * W_pad + dx.long()) # convert the displacement to a linear offset
    idx = tl_idx[None, :, None] + delta[:, :, None] + pix_off[None, None, :] # top left + displacement + pixel offset within block
    idx = idx.reshape(B, -1) # reshape to [B, number_of_blocks*block_size^2]
    
    cand = tgt_flat.gather(dim=1, index=idx).reshape(B, Nblk, Bsz2) # gather candidate from target and reshape
    cost = (ref_blocks - cand).abs().mean(dim=-1) # compute mean absolute difference per block -> [B, number_of_blocks]
    return cost

@torch.no_grad()
def diamond_search_block_matching(
        ref: torch.Tensor,
        tgt: torch.Tensor,
        block: int=16,
        stride: int=16,
        p: int=7,
        max_ldsp_iters: int=8,
        # optional smoothness
        gamma_d: float = 0.0,
        pred_flow: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """
    Returns:
        flow_blocks: integer dy/dx
        best_cost: MAD at chosen match (also penalty if enabled)
        valid: status of the chosen match
    """

    device = ref.device
    B, _, H, W = ref.shape
   
    # pad both frames by p so any displacement in [-p, p] stays inbounds
    ref_pad = F.pad(ref, (p, p, p, p), mode="replicate")
    tgt_pad = F.pad(tgt, (p, p, p, p), mode="replicate")
    tgt_flat = tgt_pad.view(B, -1) # flatten to [B, H_pad*W_pad]
    
    tl_idx, pix_off, (H_out, W_out), W_pad = make_block_indexers(H, W, block, stride, p, device)
    
    # extract reference blocks once
    ref_blocks = gather_blocks_from_padded(ref_pad, tl_idx, pix_off)
    Nblk = ref_blocks.shape[1] # store number of blocks
    
    # initial center displacement per block
    if pred_flow is None: # if no predictor is provided, start every block at (0, 0)
        dy = torch.zeros((B, Nblk), device=device, dtype=torch.int32)
        dx = torch.zeros((B, Nblk), device=device, dtype=torch.int32)
        pred_dy = pred_dx = None
    else:
        # pred_flow is currently [B, 2, H_out, W_out] so it has to be flattened to [B, number_of_blocks]
        pred_dy = pred_flow[:, 0].reshape(B, -1).round().to(torch.int32)
        pred_dx = pred_flow[:, 1].reshape(B, -1).round().to(torch.int32)
        # clamp to search range
        dy = pred_dy.clamp(-p, p)
        dx = pred_dx.clamp(-p, p)
        
    # Diamond Search patterns (relative offsets)
    # LDSP (Large Diamond Search Pattern) points satisfy |x|+|y| = 2 plus center
    ldsp = torch.tensor([
        [0, 0],
        [2, 0], [-2, 0], [0, 2], [0, -2],
        [1, 1], [1, -1], [-1, 1], [-1, -1]
        ], device=device, dtype=torch.int32)
    
    # SDSP (Small Diamond Search Pattern): |x|+|y| = 1 plus center
    sdsp = torch.tensor([
        [0, 0],
        [1, 0], [-1, 0], [0, 1], [0, -1]
        ], device = device, dtype=torch.int32)
    
    active = torch.ones((B, Nblk), device=device, dtype=torch.bool) # track which blocks still need LDSP iterations
    
    # --- LDSP iterations ---
    for _ in range(max_ldsp_iters):
        # evaluate all LDSP candidates and choose the best per block
        costs = []
        cand_dys = []
        cand_dxs = []
        
        for k in range(ldsp.shape[0]):
            # compute each candidate displacement
            cdy = (dy + ldsp[k, 0]).clamp(-p, p)
            cdx = (dx + ldsp[k, 1]).clamp(-p, p)
            
            # compute MAD cost for that candidate displacement
            cost = sad_cost_for_displacement(ref_blocks, tgt_flat, tl_idx, pix_off, cdy, cdx, W_pad)
            
            # optional: smoothness penalty around predicted locations (reward matches toward the predicted motion)
            if gamma_d != 0.0 and pred_dy is not None:
                cost = cost + gamma_d * ((cdy - pred_dy).float().pow(2) + (cdx - pred_dx).float().pow(2))
                
            costs.append(cost)
            cand_dys.append(cdy)
            cand_dxs.append(cdx)
        
        # stack costs onto shape [B, number_of_blocks, K]
        costs = torch.stack(costs, dim=-1)
        _, best_k = costs.min(dim=-1)
    
        # stack candidate dy/dx into [B, number_of_blocks, K] and pick the best one with gather
        cand_dys = torch.stack(cand_dys, dim=-1)
        cand_dxs = torch.stack(cand_dxs, dim=-1)
        best_dy = cand_dys.gather(-1, best_k[..., None]).squeeze(-1)
        best_dx = cand_dxs.gather(-1, best_k[..., None]).squeeze(-1)
        
        # if best at center -> switch to SDSP
        moved = (best_k != 0) & active
        
        # update dy/dx only for moved blocks
        dy = torch.where(moved, best_dy, dy)
        dx = torch.where(moved, best_dx, dx)
        
        # update active; if all blocks are done, break
        active = active & (best_k != 0)
        if not active.any():
            break
    
    # --- SDSP refinement ---
    costs = []
    cand_dys = []
    cand_dxs = []
    
    for k in range(sdsp.shape[0]):
        # compute each candidate displacement
        cdy = (dy + sdsp[k, 0]).clamp(-p, p)
        cdx = (dx + sdsp[k, 1]).clamp(-p, p)
        
        # compute MAD cost for that candidate displacement
        cost = sad_cost_for_displacement(ref_blocks, tgt_flat, tl_idx, pix_off, cdy, cdx, W_pad)
        
        # optional: smoothness penalty around predicted locations (reward matches toward the predicted motion)
        if gamma_d != 0.0 and pred_dy is not None:
            cost = cost + gamma_d * ((cdy - pred_dy).float().pow(2) + (cdx - pred_dx).float().pow(2))
        
        costs.append(cost)
        cand_dys.append(cdy)
        cand_dxs.append(cdx)
    
    # stack costs onto shape [B, number_of_blocks, K]
    costs = torch.stack(costs, dim=-1)
    best_cost, best_k = costs.min(dim=-1)
    
    # stack candidate dy/dx into [B, number_of_blocks, K] and pick the best one with gather
    cand_dys = torch.stack(cand_dys, dim=-1)
    cand_dxs = torch.stack(cand_dxs, dim=-1)
    dy = cand_dys.gather(-1, best_k[..., None]).squeeze(-1)
    dx = cand_dxs.gather(-1, best_k[..., None]).squeeze(-1)
    
    # reshape back to block grid [B, H_out, W_out]
    dy_map = dy.reshape(B, H_out, W_out).to(torch.int16)
    dx_map = dx.reshape(B, H_out, W_out).to(torch.int16)
    cost_map = best_cost.reshape(B, H_out, W_out)
    
    flow = torch.stack([dy_map, dx_map], dim=1) # stack into flow tensor [B, 2, H_out, W_out] and return both flow + cost map
    return {"flow_blocks": flow, "best_cost": cost_map}

@torch.no_grad()
def motion_magnitude_stats_for_pair(
        result: Dict[str, torch.Tensor],
        tau_cost: Optional[float] = None):
    flow = result["flow_blocks"].to(torch.int32)
    cost = result["best_cost"]
    
    # extract dy, dx
    dy = flow[:, 0]
    dx = flow[:, 1]
    mag = dy.abs() + dx.abs() # Manhattan distance
    
    # define valid blocks
    if tau_cost is None:
        valid = torch.ones_like(cost, dtype=torch.bool)
    else:
        valid = cost <= tau_cost # cost either given or computed based on a percentile
        
    # avoid empty valid case (replace values less than 1 with 1)
    valid_count = valid.sum(dim=(-2, -1)).clamp_min(1)
    
    mean_mag = (mag * valid).sum(dim=(-2, -1)) / valid_count # average motion magnitude over valid blocks
    frac_valid = valid.float().mean(dim=(-2, -1)) # fraction of valid blocks
    return {"mean_mag": mean_mag, "frac_valid": frac_valid}

# possible video formats
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

# recursively collect videos with a 3 digit key as they are in the dataset
def index_real_videos(folder: str):
    folder = Path(folder)
    out = {}
    for p in folder.rglob("*"):
        if p.suffix.lower() in VIDEO_EXTS:
            key = p.stem.lower() # xyz
            out[key] = p
    return out

# collect fake videos, matching their keys with the real keys
def index_fake_videos(folder: str):
    folder = Path(folder)
    out = {}
    for p in folder.rglob("*"):
        if p.suffix.lower() in VIDEO_EXTS:
            stem = p.stem.lower() # xyz_abc
            key = stem.split("_")[0] # take part before first underscore -> xyz
            out[key] = p
    return out


def rgb_to_luma(frames_rgb: torch.Tensor) -> torch.Tensor:
    """
    frames_rgb: [T, H, W, 3] float in [0, 1]
    returns: [T, 1, H, W]
    """
    r, g, b = frames_rgb[..., 0], frames_rgb[..., 1], frames_rgb[..., 2]
    y = 0.2989 * r + 0.5870 * g + 0.1140 * b # more aligned with human perception of color
    return y.unsqueeze(1)

def rgb_frame_to_luma(frame_rgb: torch.Tensor) -> torch.Tensor:
    """
    frame_rgb: [H, W, 3] float32 in [0,1] or uint8
    returns:   [1, 1, H, W] float32 in [0,1]
    """
    if frame_rgb.dtype == torch.uint8:
        frame_rgb = frame_rgb.to(torch.float32) / 255.0
    else:
        frame_rgb = frame_rgb.to(torch.float32)

    # [H,W,3] -> [H,W]
    y = 0.2989 * frame_rgb[..., 0] + 0.5870 * frame_rgb[..., 1] + 0.1140 * frame_rgb[..., 2]
    return y.unsqueeze(0).unsqueeze(0)  # [1,1,H,W] -> added batch and channel dimensions

def decode_video_to_tensor(
        path: str,
        *,
        max_frames: Optional[int] = None,
        fps: Optional[float] = None,
        end_seconds: Optional[float] = None, 
        device: Optional[torch.device] = "cuda") -> torch.Tensor:
    """
    Decode video into frames_rgb [T, H, W, 3] float32 in [0, 1]
    """
    # return video shaped in [T, H, W, C]
    video, _, info = read_video(path, pts_unit="sec", end_pts=end_seconds, output_format="THWC")

    if video.numel() == 0:
        raise ValueError(f"No frames decoded from {path}")

    # optional FPS subsampling
    if fps is not None:
        src_fps = float(info.get("video_fps", 0.0)) if isinstance(info, dict) else 0.0
        if src_fps > 0 and fps > 0 and src_fps != fps:
            step = max(int(round(src_fps / fps)), 1)
            video = video[::step]

    # convert to float in [0,1]
    if video.dtype == torch.uint8:
        frames_rgb = video.to(torch.float32) / 255.0
    else:
        frames_rgb = video.to(torch.float32)
        if frames_rgb.max() > 1.5: # guard against overshoots to avoid normalizing twice
            frames_rgb = frames_rgb / 255.0

    # ensure there are 3 channels
    if frames_rgb.shape[-1] == 4:
        frames_rgb = frames_rgb[..., :3]
    elif frames_rgb.shape[-1] != 3:
        raise ValueError(f"Expected 3 channels but got {frames_rgb.shape[-1]} from {path}")

    # consider only frames up until a point
    if max_frames is not None:
        frames_rgb = frames_rgb[:max_frames]

    if device is not None:
        frames_rgb = frames_rgb.to(device, non_blocking=True)

    return frames_rgb
        
@torch.no_grad()
def compute_video_motion_score(
        video_path: str,
        device: str = "cuda",
        delta: int = 1,
        max_frames: Optional[int] = None,
        fps: Optional[float] = None,
        block: int = 16,
        stride: int = 16,
        p: int = 7,
        pair_step: int = 1,
        max_ldsp_iters: int = 8,
        gamma_d: float = 0.0,
        tau_cost: Optional[float] = None) -> dict:

    # decode on CPU since GPU memory filled up faster during trials
    end_seconds = (max_frames / fps) if (max_frames and fps) else None
    frames_rgb = decode_video_to_tensor(video_path, device=None, max_frames=max_frames, fps=fps, end_seconds=end_seconds)  # [T,H,W,3] on CPU
    T = frames_rgb.shape[0]
    # if not enough frames return NaNs
    if T <= delta:
        return {
            "video": str(video_path),
            "mean_mag_video": float("nan"),
            "p90_mag_video": float("nan"),
            "p95_mag_video": float("nan"),
            "p97_mag_video": float("nan"),
            "p99_mag_video": float("nan"),
            "mean_frac_valid": 0.0
        }

    # initialize prediction flow
    pred_flow = None
    mean_mags = []
    frac_valids = []

    # loop over frame indices in steps of pair_step
    for t in range(0, T - delta, pair_step):
        # move only 2 frames to GPU
        ref_rgb = frames_rgb[t].to(device, non_blocking=True)
        tgt_rgb = frames_rgb[t + delta].to(device, non_blocking=True)

        # convert those 2 frames to tensors
        ref = rgb_frame_to_luma(ref_rgb)  # [1,1,H,W] on GPU
        tgt = rgb_frame_to_luma(tgt_rgb)

        # run block matching
        result = diamond_search_block_matching(
            ref, tgt,
            block=block, stride=stride, p=p,
            max_ldsp_iters=max_ldsp_iters,
            gamma_d=gamma_d,
            pred_flow=pred_flow
        )

        # compute mean Manhattan motion and fraction of valid matches
        stats = motion_magnitude_stats_for_pair(result, tau_cost=tau_cost)
        mean_mags.append(stats["mean_mag"])
        frac_valids.append(stats["frac_valid"])

        # update pred_flow
        pred_flow = result["flow_blocks"].to(torch.float32)

        # free per-iteration tensors to free up memory
        del ref_rgb, tgt_rgb, ref, tgt, result, stats

    # concatenate stats into 1D tensors
    mean_mags = torch.cat(mean_mags, dim=0)
    frac_valids = torch.cat(frac_valids, dim=0)

    # return mean magnitude over pairs and quantiles over per-frame-pair mean motion
    return {
        "video": str(video_path),
        "mean_mag_video": mean_mags.mean().item(),
        "p90_mag_video": mean_mags.quantile(0.90).item(),
        "p95_mag_video": mean_mags.quantile(0.95).item(),
        "p97_mag_video": mean_mags.quantile(0.97).item(),
        "p99_mag_video": mean_mags.quantile(0.99).item(),
        "mean_frac_valid": frac_valids.mean().item()
    }

@torch.no_grad()
def estimate_tau_cost_from_real(
    real_dir: str,
    percentile: float = 0.97,
    n_videos: int = 50,
    max_frames: int = 150,
    fps: float | None = 10,
    device: str = "cuda",
    **motion_kwargs
) -> float:
    """
    Collect best_cost samples from real videos and return percentile threshold.
    """
    real_map = index_real_videos(real_dir) # index real videos
    keys = list(real_map.keys())
    if not keys:
        raise RuntimeError(f"No real videos found in {real_dir}")

    random.seed(42)
    random.shuffle(keys)
    keys = keys[:min(n_videos, len(keys))] # keep 50 videos

    costs = []
    for k in tqdm(keys, desc="Calibrating tau_cost"):
        path = str(real_map[k])

        # decode on CPU then stream 2 frames to GPU per step
        frames_rgb = decode_video_to_tensor(path, device=None, max_frames=max_frames, fps=fps)
        T = frames_rgb.shape[0]
        if T <= 1:
            continue

        # run matching
        pred_flow = None
        for t in range(T - 1):
            ref = rgb_frame_to_luma(frames_rgb[t].to(device, non_blocking=True))
            tgt = rgb_frame_to_luma(frames_rgb[t+1].to(device, non_blocking=True))

            result = diamond_search_block_matching(ref, tgt, pred_flow=pred_flow, **motion_kwargs)
            cost_map = result["best_cost"]  # [1, H_out, W_out]
            costs.append(cost_map.reshape(-1).detach().float().cpu())

            pred_flow = result["flow_blocks"].to(torch.float32)

            # optional: stop early once there are enough samples
            if len(costs) >= 200:  # approx 200 frames worth of cost maps across videos
                break
        if len(costs) >= 200:
            break

    if not costs:
        raise RuntimeError("Could not collect any best_cost samples for tau calibration.")

    all_costs = torch.cat(costs, dim=0) # concatenate all costs
    tau = torch.quantile(all_costs, percentile).item() # take desired quantile as tau
    return tau

def run_experiment(
        real_dir: str,
        fake_dirs: list[str],
        out_csv: str,
        **motion_kwargs):
    
    real_map = index_real_videos(real_dir) # index real videos
    
    # compute scores for every real video and store them
    real_stats_map = {}
    for name, real_path in tqdm(real_map.items(), desc="Real", total=len(real_map)):
        real_stats_map[name] = compute_video_motion_score(str(real_path), **motion_kwargs)
        gc.collect(); torch.cuda.empty_cache()
    
    results = []
    
    # for each fake folder, index its fake videos and iterate the real list
    for fake_dir in fake_dirs:
        fake_map = index_fake_videos(fake_dir)
        
        for name, real_path in tqdm(
                real_map.items(),
                desc=f"Fake: {Path(fake_dir).name}",
                total=len(real_map),
                leave=True):
            if name not in fake_map:
                continue
        
            fake_path = fake_map[name]
            
            real_stats = real_stats_map[name]
            fake_stats = compute_video_motion_score(str(fake_path), **motion_kwargs)
            
            # add a row with real metrics, fake metrics, deltas and validity fractions for each video
            results.append({
                "video_name": name,
                "fake_folder": fake_dir,

                "real_mean_mag": real_stats["mean_mag_video"],
                "real_p95_mag": real_stats["p95_mag_video"],
                "real_p97_mag": real_stats["p97_mag_video"],
                "real_p99_mag": real_stats["p99_mag_video"],

                "fake_mean_mag": fake_stats["mean_mag_video"],
                "fake_p95_mag": fake_stats["p95_mag_video"],
                "fake_p97_mag": fake_stats["p97_mag_video"],
                "fake_p99_mag": fake_stats["p99_mag_video"],

                "delta_mean_mag": fake_stats["mean_mag_video"] - real_stats["mean_mag_video"],
                "delta_p95_mag": fake_stats["p95_mag_video"] - real_stats["p95_mag_video"],
                "delta_p97_mag": fake_stats["p97_mag_video"] - real_stats["p97_mag_video"],
                "delta_p99_mag": fake_stats["p99_mag_video"] - real_stats["p99_mag_video"],

                "real_frac_valid": real_stats["mean_frac_valid"],
                "fake_frac_valid": fake_stats["mean_frac_valid"]})
            
            del real_stats, fake_stats
            gc.collect()
            torch.cuda.empty_cache()
    
    # write to CSV
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else [])
        if results:
            w.writeheader()
            w.writerows(results)
    
    return results

def main():
    parser = argparse.ArgumentParser(
        description="Comparing motion magnitude between real and forged videos"
    )
    
    parser.add_argument("--real_dir", type=str, required=True)
    parser.add_argument("--fake_dirs", type=str, nargs="+", required=True)
    parser.add_argument("--output_csv", type=str, default="motion_results_tau.csv")
    parser.add_argument("--device", type=str, default="cuda")
    
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--search_radius", type=int, default=7)
    parser.add_argument("--delta", type=int, default=1)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--pair_step", type=int, default=1)
    parser.add_argument("--gamma_d", type=float, default=0.0)
    parser.add_argument("--calibrate_tau", action="store_true")
    parser.add_argument("--tau_percentile", type=float, default=0.97)
    parser.add_argument("--tau_cost", type=float, default=None)
    
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable, switching to CPU")
        device = "cpu"
        
    print("=======================================")
    print("Block matching deepfake motion analysis")
    print("=======================================")
    print(f"Device: {device}")
    print(f"Block size: {args.block}")
    print(f"Stride: {args.stride}")
    print(f"Search radius: {args.search_radius}")
    print(f"Delta (frame gap): {args.delta}")
    print("=======================================")
    
    if args.calibrate_tau and args.tau_cost is None:
        args.tau_cost = estimate_tau_cost_from_real(
            real_dir=args.real_dir,
            percentile=args.tau_percentile,
            n_videos=50,
            max_frames=args.max_frames,
            fps=args.fps,
            device=device,
            block=args.block,
            stride=args.stride,
            p=args.search_radius,
            max_ldsp_iters=8,
            gamma_d=args.gamma_d,
    )
    print(f"[tau_cost] calibrated tau_cost={args.tau_cost:.6f} (percentile={args.tau_percentile})")
    
    results = run_experiment(
        real_dir=args.real_dir,
        fake_dirs=args.fake_dirs,
        out_csv=args.output_csv,
        device=device,
        delta=args.delta,
        max_frames=args.max_frames,
        fps=args.fps,
        pair_step=args.pair_step,
        block=args.block,
        stride=args.stride,
        p=args.search_radius,
        gamma_d=args.gamma_d,
        tau_cost=args.tau_cost)
    
    print(f"\nFinished. Results saved to {args.output_csv}")
    print(f"Total comparisons: {len(results)}")
    
    if len(results) > 0:
        deltas = [r["delta_mean_mag"] for r in results]
        avg_delta = sum(deltas) / len(deltas)
        print(f"\nAverage motion difference: {avg_delta:.4f}")
        if avg_delta > 0:
            print("Fake videos show larger block displacement")
        else:
            print("Fake videos do not show larger displacement")
            
if __name__ == "__main__":
    main()