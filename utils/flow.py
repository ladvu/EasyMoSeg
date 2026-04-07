import torch
import numpy as np
from einops import reduce
import cv2
import os
def warp_tensor(flow: torch.Tensor, image: torch.Tensor):
    """
    Warp an image using optical flow with PyTorch's grid_sample function.
    
    Args:
        flow: optical flow tensor of shape (B, H, W, 2) containing (dx, dy) displacements
        image: input image tensor of shape (B, H, W, C)
        
    Returns:
        warped image tensor with same shape as input image
    """
    if flow.dim() == 3:
        flow = flow.unsqueeze(0)
    if image.dim() == 3:
        image = image.unsqueeze(0)
    B, H, W, _ = image.shape
    
    # Create normalized coordinate grids
    v, u = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    uv = torch.stack((u, v), dim=-1).float().to(flow.device)  # (H, W, 2)
    uv = uv.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, 2)
    grid = uv + flow

    grid[..., 0] = 2.0 * grid[..., 0] / (W - 1) - 1.0  # Normalize to [-1, 1]
    grid[..., 1] = 2.0 * grid[..., 1] / (H - 1) - 1.0  # Normalize to [-1, 1]

    warped = torch.nn.functional.grid_sample(
        image.permute(0, 3, 1, 2),  # (B, C, H, W)
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True
    ).permute(0, 2, 3, 1)  # (B, H, W, C)

    return warped
def compute_flow_masks(
    fwd_flows: torch.Tensor, 
    bwd_flows: torch.Tensor,
    alpha: float = 0.5,
    beta: float = 0.5
):

    bwd2fwd_flow = warp_tensor(fwd_flows, bwd_flows)
    fwd_lr_error = torch.norm(fwd_flows + bwd2fwd_flow, dim=-1)
    fwd_mask = (
        fwd_lr_error
        < alpha
        * (torch.norm(fwd_flows, dim=-1) + torch.norm(bwd2fwd_flow, dim=-1))
        + beta
    )

    fwd2bwd_flow = warp_tensor(bwd_flows, fwd_flows)
    bwd_lr_error = torch.norm(bwd_flows + fwd2bwd_flow, dim=-1)

    bwd_mask = (
        bwd_lr_error
        < alpha
        * (torch.norm(bwd_flows, dim=-1) + torch.norm(fwd2bwd_flow, dim=-1))
        + beta
    )
    return fwd_mask, bwd_mask

def process_single_frame(
    idx: int,
    fwd_flows_np: np.ndarray,
    bwd_flows_np: np.ndarray,
    fwd_masks_np: np.ndarray,
    bwd_masks_np: np.ndarray,
    H: int,
    W: int,
    num_frames: int,
    save_dir: str = None,
    max_points: int = 5000,
    use_ransac: bool = True,
    ransac_threshold: float = 0.01,
    ransac_confidence: float = 0.99,
    ransac_max_iters: int = 1000,
) -> np.ndarray:
    """
    Process a single frame to compute sampson error and mask.
    Works with numpy arrays to avoid CUDA/multiprocessing issues.
    """
    # Create UV grid
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing='ij'
    )
    xx = 2 * (xx + 0.5) / W - 1
    yy = 2 * (yy + 0.5) / H - 1
    x1 = np.stack([xx.ravel(), yy.ravel()], axis=-1)  # (H*W, 2)
    
    err_list = []
    
    for step in [1]:
        # Backward flow
        if idx - step >= 0:
            bwd_flow = bwd_flows_np[idx].astype(np.float32)
            bwd_mask = bwd_masks_np[idx]
            flow = np.stack([
                2.0 * bwd_flow[..., 0] / (W - 1),
                2.0 * bwd_flow[..., 1] / (H - 1),
            ], axis=-1).astype(np.float32)
            x2 = (x1 + flow.reshape(-1, 2)).astype(np.float32)  # (H*W, 2)
            x_mask = bwd_mask.reshape(-1)
            
            if x_mask.sum() > 8:  # Need at least 8 points for fundamental matrix
                x1_valid = x1[x_mask]
                x2_valid = x2[x_mask]
                
                if len(x1_valid) > max_points:
                    indices = np.random.choice(len(x1_valid), max_points, replace=False)
                    x1_valid = x1_valid[indices]
                    x2_valid = x2_valid[indices]
                
                if use_ransac:
                    F, _ = cv2.findFundamentalMat(
                        x1_valid, x2_valid, 
                        cv2.FM_RANSAC,
                        ransacReprojThreshold=ransac_threshold,
                        confidence=ransac_confidence,
                        maxIters=ransac_max_iters
                    )
                else:
                    F, _ = cv2.findFundamentalMat(x1_valid, x2_valid, cv2.FM_LMEDS)
                if F is not None:
                    F = F.astype(np.float32)
                    # Compute Sampson error
                    err = compute_sampson_error(
                        x1,
                        x2, 
                        F,
                        bwd_mask,
                        H, 
                        W
                    )
                    # x1_homo = np.concatenate([x1, np.ones((x1.shape[0], 1))], axis=1)
                    # x2_homo = np.concatenate([x2, np.ones((x2.shape[0], 1))], axis=1)
                    # Fx1 = x1_homo @ F.T
                    # Fx2 = x2_homo @ F
                    # err = (np.sum(x2_homo * Fx1, axis=1) ** 2) / (
                    #     Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Fx2[:, 0] ** 2 + Fx2[:, 1] ** 2 + 1e-8
                    # )
                    # err = err.reshape(H, W)
                    # err = err * bwd_mask.astype(np.float32)
                    err_list.append(err)
        
        # Forward flow
        if idx + step < num_frames:
            fwd_flow = fwd_flows_np[idx].astype(np.float32)
            fwd_mask = fwd_masks_np[idx]
            flow = np.stack([
                2.0 * fwd_flow[..., 0] / (W - 1),
                2.0 * fwd_flow[..., 1] / (H - 1),
            ], axis=-1).astype(np.float32)
            x2 = (x1 + flow.reshape(-1, 2)).astype(np.float32)  # (H*W, 2)
            x_mask = fwd_mask.reshape(-1)
            
            if x_mask.sum() > 8:  # Need at least 8 points for fundamental matrix
                x1_valid = x1[x_mask]
                x2_valid = x2[x_mask]
                if len(x1_valid) > max_points:
                    indices = np.random.choice(len(x1_valid), max_points, replace=False)
                    x1_valid = x1_valid[indices]
                    x2_valid = x2_valid[indices]
                
                if use_ransac:
                    F, _ = cv2.findFundamentalMat(
                        x1_valid, x2_valid, 
                        cv2.FM_RANSAC,
                        ransacReprojThreshold=ransac_threshold,
                        confidence=ransac_confidence,
                        maxIters=ransac_max_iters
                    )
                else:
                    F, _ = cv2.findFundamentalMat(x1_valid, x2_valid, cv2.FM_LMEDS)
                if F is not None:
                    F = F.astype(np.float32)
                    # Compute Sampson error
                    err = compute_sampson_error(
                        x1,
                        x2, 
                        F,
                        fwd_mask,
                        H, 
                        W
                    )
                    # x1_homo = np.concatenate([x1, np.ones((x1.shape[0], 1))], axis=1)
                    # x2_homo = np.concatenate([x2, np.ones((x2.shape[0], 1))], axis=1)
                    # Fx1 = x1_homo @ F.T
                    # Fx2 = x2_homo @ F
                    # err = (np.sum(x2_homo * Fx1, axis=1) ** 2) / (
                    #     Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Fx2[:, 0] ** 2 + Fx2[:, 1] ** 2 + 1e-8
                    # )
                    # err = err.reshape(H, W)
                    # err = err * fwd_mask.astype(np.float32)
                    err_list.append(err)
    
    if len(err_list) > 0:
        err = np.maximum.reduce(err_list)
        # sqrt may be have better result
        err = np.sqrt(err)
    else:
        err = np.zeros((H, W), dtype=np.float32)
    
    # if vis_dir is not None:
    #     mask = skimage.morphology.binary_opening(
    #         err > 0.005, 
    #         skimage.morphology.disk(1)
    #     )
    #     mask = skimage.morphology.dilation(mask, skimage.morphology.disk(2))
    #     Image.fromarray((mask.astype(np.uint8) * 255)).save(
    #         os.path.join(vis_dir, f"{idx:05d}.png")
    #     )
    #     err_vis = err / err.max()
    #     Image.fromarray(
    #         (err_vis * 255.0).astype(np.uint8),
    #         os.path.join(vis_dir, f"{idx:05d}_error.png"),
    #     )
    np.save(
        os.path.join(save_dir, f"{idx:05d}.npy"),
        err.astype(np.float32)
    )
    
    return err

def compute_sampson_error(
    x1: np.ndarray,
    x2: np.ndarray,
    F: np.ndarray,
    mask: np.ndarray,
    H: int, 
    W: int,
):
    # Ensure consistent data types
    x1 = x1.astype(np.float32)
    x2 = x2.astype(np.float32)
    F = F.astype(np.float32)
    
    # Create homogeneous coordinates manually to avoid concatenate issues with numba
    ones_col = np.ones((x1.shape[0], 1), dtype=np.float32)
    x1_homo = np.column_stack((x1, ones_col))
    x2_homo = np.column_stack((x2, ones_col))
    
    Fx1 = x1_homo @ F.T
    Fx2 = x2_homo @ F
    err = (np.sum(x2_homo * Fx1, axis=1) ** 2) / (
        Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Fx2[:, 0] ** 2 + Fx2[:, 1] ** 2 + 1e-8
    )
    err = err.reshape(H, W)
    err = err * mask.astype(np.float32)
    return err

@torch.no_grad()
def compute_motion_scores_chunked(
    errors: torch.Tensor,
    fwd_masks: torch.Tensor,
    bwd_masks: torch.Tensor,
    obj_ids_masks: torch.Tensor,
    fwd_weights: torch.Tensor,
    bwd_weights: torch.Tensor,
    chunk_size: int = 10,
    filter_time_thres: float = 1e-4
):
    """
    Compute object motion scores in chunks to reduce memory usage.
    
    Args:
        errors: Error tensor (S, H, W) - should be on CPU
        fwd_masks: Forward masks (S, H, W) - should be on CPU
        bwd_masks: Backward masks (S, H, W) - should be on CPU
        obj_ids_masks: Object ID masks (S, O, H, W) - should be on CPU
        fwd_weights: Forward weights (S, H, W) - should be on CPU
        bwd_weights: Backward weights (S, H, W) - should be on CPU
        chunk_size: Number of objects to process at once
        filter_time_thres: Threshold for filtering static frames
    
    Returns:
        obj_motions: Motion scores for each object (O,) - on CPU
    """
    s, o, H, W = obj_ids_masks.shape
    obj_motions = torch.zeros(o, dtype=torch.float32)
    
    # Get device for computation (prefer CUDA if available)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Process objects in chunks
    error_objs = []
    for chunk_start in range(0, s, chunk_size):
        chunk_end = min(chunk_start + chunk_size, s)
        
        # Move chunk data to device
        obj_masks_chunk = obj_ids_masks[chunk_start:chunk_end].to(device)  # (S, chunk_size, H, W)
        errors_chunk = errors[chunk_start:chunk_end].to(device)
        fwd_masks_chunk = fwd_masks[chunk_start:chunk_end].to(device)
        bwd_masks_chunk = bwd_masks[chunk_start:chunk_end].to(device)
        fwd_weights_chunk = fwd_weights[chunk_start:chunk_end].to(device)
        bwd_weights_chunk = bwd_weights[chunk_start:chunk_end].to(device)
        
        # Compute flow masks and weights for this chunk (do processing on GPU)
        flow_masks_chunk = fwd_masks_chunk & bwd_masks_chunk
        flow_weights_chunk = torch.amax(torch.stack([fwd_weights_chunk, bwd_weights_chunk], 0), 0)
        weights_chunk = 1 / ((flow_weights_chunk + 1)**2).unsqueeze(1)
        
        # Compute flow object masks for this chunk
        flow_obj_masks_chunk = flow_masks_chunk.unsqueeze(1) & obj_masks_chunk  # (chunk_size, o, H, W)
        
        # Compute error for this chunk
        error_obj_chunk = errors_chunk.unsqueeze(1) * flow_obj_masks_chunk.float() * weights_chunk  # (chunk_size,o, H, W)
        
        # Reduce to get per-frame per-object errors
        error_sum = reduce(error_obj_chunk, "s o h w -> s o", "sum")
        weight_sum = reduce(obj_masks_chunk.float() * weights_chunk, "s o h w -> s o", "sum").clamp(min=1.0)
        error_obj_chunk = error_sum / weight_sum  # (chunk_size, o)
        error_objs.append(error_obj_chunk)

        # Clear intermediate tensors to free GPU memory
        # del obj_masks_chunk, errors_chunk, fwd_masks_chunk, bwd_masks_chunk, fwd_weights_chunk, bwd_weights_chunk
        # del flow_masks_chunk, flow_weights_chunk, weights_chunk, flow_obj_masks_chunk
        # del error_sum, weight_sum
        torch.cuda.empty_cache()
        
    # Filter static frames
    error_objs = torch.cat(error_objs, dim=0)
    static_frames = error_objs < filter_time_thres
    error_objs[static_frames] = 0.0
    
    # Compute motion scores for this chunk
    motion_sum = reduce(error_objs, "s o -> o", "sum")
    valid_frame_count = reduce((~static_frames).float(), "s o -> o", "sum").clamp(min=1.0)
    
    # Store results (move back to CPU)
    obj_motions = (motion_sum / valid_frame_count).cpu()
    
    return obj_motions