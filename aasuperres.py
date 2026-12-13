# Copyright (c) 2026 Aaron Michael Cohen (aaron.michael.cohen@gmail.com)
#
# Dual-licensed under GNU GPLv3 and a Commercial License:
# - Open-Source / Personal / darktable Use: Licensed under the GNU General
#   Public License v3.0 (GPL-3.0). See LICENSE for details.
# - Proprietary / Commercial Use: Incorporation into closed-source or
#   proprietary commercial software or services without GPL-3.0 compliance
#   requires a separate paid commercial license from the copyright holder.
#

"""
================================================================================
One-Shot 2x Super-Resolution U-Net — Optimization & PSNR Progression Log
Test Image: Woodpecker Benchmark (0.5x -> 1.0x RGB validation)
File Relative Path: ../20260307_0105-full.tif, ../20260307_0105-full_downsample.tif
Total Gain Over Bicubic: +1.1151 dB (30.3640 dB -> 31.4791 dB)
================================================================================

1. Bicubic Baseline (2x upsample only)
   PSNR: 30.3640 dB

2. Lightweight 2-Level RGB U-Net (32 -> 64 -> 128, no BatchNorm, bilinear upsample,
   zero-initialized linear out_conv, float32, L1Loss, residual_scale=64.0)
   PSNR: 30.9765 dB  (+0.6125 dB)

3. Mixed-Precision Training (torch.amp.autocast("mps", dtype=torch.bfloat16)
   with float32 master weights)
   PSNR: 31.0429 dB  (+0.0664 dB)

4. Reflect Padding + Per-Sample Random Flips & Transpose Augmentations
   PSNR: 31.1307 dB  (+0.0878 dB)

5. Spatial Edge-Gradient Loss (L1WithGradientLoss, grad_weight=0.05)
   PSNR: 31.1882 dB  (+0.0575 dB)

6. Residual Target Scaling Tuned to 128.0 (tested 32 -> 31.0815, 64 -> 31.1882,
   96 -> 31.2125, 128 -> 31.2172)
   PSNR: 31.2172 dB  (+0.0290 dB)

7. Gradient Loss Weight Tuned to 0.10 (tested 0.15 -> 31.2353, 0.10 -> 31.2401,
   zero edge haloing)
   PSNR: 31.2401 dB  (+0.0229 dB)

8. Pure PyTorch Iterative Back-Projection (iterations=3, alpha=0.50;
   tested 4 iters -> 31.4099, 3 iters -> 31.4152)
   PSNR: 31.4152 dB  (+0.1751 dB)

9. Padding Tightened to Multiple of 8 + 2-Way Inference Self-Ensemble
   (Identity + Transpose; outperformed 4-way, 5-way, and 8-way ensembles)
   PSNR: 31.4336 dB  (+0.0184 dB)
   [Note: Single top-level RNG seed locked determinism at 31.4108 dB before
    scheduler change; MaxPool2d(2) retained after stride=2 conv dropped to 31.3502 dB]

10. CosineAnnealingLR Scheduler (T_max=32, eta_min=1e-5 with Adam lr=1e-3,
    replacing StepLR(step_size=10, gamma=0.1))
    PSNR: 31.4579 dB  (+0.0243 dB from deterministic 31.4108 dB / +0.0471 dB)

11. Multi-Scale Patch Sizes [48, 64, 96, 128] (added 48x48 to)
    PSNR: 31.4674 dB  (+0.0095 dB)

12. Contrast-Biased Crop Selection (80% best-of-3 precomputed edge-energy
    candidates + 20% random floor inside unpadded interior)
    PSNR: 31.4791 dB  (+0.0117 dB)

13. Cosine Annealing tuning to prevent last epoch drop offs,
    N_EPOCHS = 30, COSINE_ANNEALING_TMAX = 34
    PSNR: 31.4864 dB  (+0.0073 dB)

14. Optional two-layer sequential bottleneck windowed self-attention,
    using --attention flag.
    Window size = 16
    Heads = 1
    Layers = 2
    Per head and layer scaling and alpha.
    PSNR: 31.5231 dB (+0.0367 dB)

Production Inference & I/O Pipeline:
- End-to-end 16-bit TIFF support (uint16 / 65535.0 -> float32 [0, 1] -> uint16)
- Tiled 2-way inference (1024x1024 tiles, 896x896 core, 64px margin) to avoid
  MPS 32-bit convolution indexing limits on multi-megapixel images
- Un-pad in float32 -> optional cv2.INTER_AREA downscale to target print MP/edge

================================================================================
"""

import sys
import gc
import argparse
import random
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import torch.nn.functional as F
import cv2

CNN_KERNEL_SIZE = 5
CNN_PADDING_SIZE = 2
RELU_LEAK_FACTOR_SLOPE = 0.4
DIFFERENCE_SCALING_FACTOR = 128.0
BATCH_SIZE = 16
DATASET_SIZE = BATCH_SIZE*128
SHUFFLE_BATCH = True
PADDING_SHIFT = 3
PADDING_FACTOR = 1 << PADDING_SHIFT
N_EPOCHS = 30
COSINE_ANNEALING_TMAX = 34
CROP_PATCH_SIZES = [(48, 48), (64, 64), (96, 96), (128, 128)]
GPU_TORCH_FLOAT_DATATYPE = torch.float32

# global device settings to be determined in __main__
device_name = None
device = None
USE_BF16 = None
VERBOSE_FLAG = False
PROGRESS_FLAG = True

# functions to determine GPU device and capabilities
def supports_bf16_autocast(device_name):
    """
    Check for support of bf16 on autocast.
    Autocast makes the forward pass more efficient
    while preserving the precision of the computed weight
    matricies.
    Need to handle some special cases here.
    Intel XPU is supported on both Arc and Iris, however
    on Iris the Intel Pytorch library falsly reports that
    is_bf16_supported is True, so we have to check for that
    case, using the XPU full Intel device name.
    On CUDA we have to check for both autocast and bf16.
    On Apple MPS bf16 is always supported in autocast.
    On Intel bf16 autocast is supported on at least some Arc.
    Bare CPU is supported, but it is very slow.
    """
    if not torch.amp.autocast_mode.is_autocast_available(device_name):
        return False

    if device_name == "cuda":
        return torch.cuda.is_bf16_supported()
    elif device_name == "xpu" and ("Iris" not in torch.xpu.get_device_name(0)):
        return torch.xpu.is_bf16_supported()
    elif device_name == "mps":
        return True
    elif device_name == "cpu":
        return True
    else:
        return False


def determine_gpu_device_name():
    name = 'cuda' if torch.cuda.is_available() \
        else 'xpu' if torch.xpu.is_available() \
        else 'mps' if torch.backends.mps.is_available() \
        else 'cpu'
    return name

def verbose(msg):
    # display detailed messages if requested
    if VERBOSE_FLAG:
        sys.stderr.write(msg)
        sys.stderr.flush()

def progress_bar(pcnt):
    if PROGRESS_FLAG:
        print(f"PROGRESS:{pcnt:0.3}", flush=True)

def pad_to_multiple_of_two(image, multiple=2, padding_value=0):
    """
    Pads an image so that its height and width become a multiple of the specified number.
    """
    # 1. Get current image dimensions
    height, width = image.shape[:2]

    # 2. Calculate how many pixels need to be added
    pad_h = (multiple - (height % multiple)) % multiple
    pad_w = (multiple - (width % multiple)) % multiple

    # 3. Distribute the padding evenly to both sides (symmetric padding)
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    # 4. Apply the padding using OpenCV
    # You can change cv2.BORDER_CONSTANT to cv2.BORDER_REFLECT or cv2.BORDER_REPLICATE
    padded_image = cv2.copyMakeBorder(
        image,
        top, bottom, left, right,
        borderType=cv2.BORDER_REFLECT,
        value=[padding_value] * 3 if len(image.shape) == 3 else padding_value
    )

    return padded_image, top, bottom, left, right

def normalize_cv2_image_to_rgb(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        return img[:,:,:3]
    else:
        return img


class ScalingDataset(Dataset):
    def __init__(self, base_image_path, dataset_size):
        """
        Create pairs of input and output images
        The image_in of each pair is a source image downsampled and upscaled,
        The image_out of each pair is the source image for the pair.
        Make a pair of images for each down sampled image from the image_path until
        the minimum dimension gets too small.
        keep image in cv2.COLOR_BGR format for processing
        """
        self.dataset_size = dataset_size
        self.crop_size = (None, None)

        root_image = normalize_cv2_image_to_rgb(cv2.imread(base_image_path, cv2.IMREAD_UNCHANGED))
        root_image, self.pad_top, self.pad_bottom, self.pad_left, self.pad_right = pad_to_multiple_of_two(root_image, PADDING_FACTOR)
        self.root_image = root_image

        max_val = 65535.0 if self.root_image.dtype == np.uint16 else 255.0

        self.image_out =  torch.tensor(np.array(root_image)/max_val).permute(2, 0, 1).to(device=device, dtype=GPU_TORCH_FLOAT_DATATYPE)
        downsample_image = cv2.resize(root_image, dsize=None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        upscale_image = cv2.resize(downsample_image, dsize=(root_image.shape[1], root_image.shape[0]), interpolation=cv2.INTER_CUBIC)
        self.base_image_in = torch.tensor(np.array(upscale_image)/max_val).permute(2, 0, 1).to(device=device, dtype=GPU_TORCH_FLOAT_DATATYPE)

        # precompute edge energy at each point
        self.energy_grids = self.build_energy_grids(self.image_out, CROP_PATCH_SIZES)

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        """
        Select a crop of the image randomly placed.
        This keeps the batch size constant

        Note here that we only want to sample within the original unpadded image
        We are sampling here for the highest energy patch but sometimes
        we just pick randomly.
        """
        height, width = self.image_out.shape[1:]
        num_candidates = 3 if random.random() < 0.80 else 1
        best_y, best_x = 0, 0
        best_energy = -1.0
        for _ in range(num_candidates):
            start_y, start_x = random.randrange(self.pad_top, height - self.crop_size[0]), random.randrange(self.pad_left, width - self.crop_size[1])
            energy = self.energy_grids[self.crop_size[0]][start_y, start_x]
            if energy > best_energy:
                best_energy = energy
                best_y, best_x = start_y, start_x
        start_y, start_x = best_y, best_x
        end_y, end_x = best_y + self.crop_size[0], best_x + self.crop_size[1]

        # create the input image slice...
        image_in = self.base_image_in[:, start_y:end_y, start_x:end_x]
        # create the matching output image slice
        image_out = (self.image_out[:, start_y:end_y, start_x:end_x] - image_in)*DIFFERENCE_SCALING_FACTOR
        return self.flip_and_transpose_crop_randomly(image_in, image_out)

    def update_batch_parameters(self):
        self.crop_size = random.choice(CROP_PATCH_SIZES)

    def flip_and_transpose_crop_randomly(self, image_in, image_out):
        """
        Applies independent random flips and transpose to a single (C, H, W) crop pair.
        This helps to minimize positional and axis bias in the learning.
        """
        if random.random() < 0.5:
            image_in = torch.flip(image_in, dims=[-1])
            image_out = torch.flip(image_out, dims=[-1])
        if random.random() < 0.5:
            image_in = torch.flip(image_in, dims=[-2])
            image_out = torch.flip(image_out, dims=[-2])
        if random.random() < 0.5:
            image_in = image_in.transpose(-2, -1)
            image_out = image_out.transpose(-2, -1)
        return image_in.contiguous(), image_out.contiguous()

    def build_energy_grids(self, training_image, patch_sizes):
        """
        Precomputes a 2D edge-energy lookup grid for every valid top-left (y, x)
        coordinate in the unpadded (3, H, W) tensor for each patch size.
        """
        # aligned (H - 1, W - 1) gradient magnitude map
        dx = (training_image[:, :-1, 1:] - training_image[:, :-1, :-1]).abs().mean(dim=0)
        dy = (training_image[:, 1:, :-1] - training_image[:, :-1, :-1]).abs().mean(dim=0)
        edge_map = (dx + dy).unsqueeze(0).unsqueeze(0)  # (1, 1, H - 1, W - 1)

        grids = {}
        for ps in patch_sizes:
            # output shape: (H - ps + 1, W - ps + 1) — covers every valid patch (start_y, start_x)
            scores = F.avg_pool2d(edge_map, kernel_size=ps[0] - 1, stride=1).squeeze().cpu().numpy()
            grids[ps[0]] = scores

        return grids


class Identity(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


class DownConv(nn.Module):
    def __init__(self, ni, no, maxpool=True):
        super().__init__()
        self.model = nn.Sequential(
            nn.MaxPool2d(2) if maxpool else Identity(),
            nn.Conv2d(ni, no, CNN_KERNEL_SIZE, padding=CNN_PADDING_SIZE),
            nn.LeakyReLU(RELU_LEAK_FACTOR_SLOPE, inplace=True),
            )

    def forward(self, x):
        return self.model(x)


class UpConv(nn.Module):
    def __init__(self, ni, no, maxpool=True):
        super().__init__()
        self.convtranspose = nn.Conv2d(ni, no, 3, padding='same')

        self.convlayers = nn.Sequential(
            nn.Conv2d(no+no, no, CNN_KERNEL_SIZE, padding=CNN_PADDING_SIZE),
            nn.LeakyReLU(RELU_LEAK_FACTOR_SLOPE, inplace=True),
            )

    def forward(self, x, y):
        x = self.convtranspose(x)
        x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        x = torch.cat([x, y], axis=1)
        x = self.convlayers(x)
        return x


class MultiheadBottleneckPatchAttention(nn.Module):
    def __init__(self, channels = 64, window_size = 16, n_heads = 2, temperature = 0.1):
        super().__init__()
        self.window_size = window_size
        self.temperature = temperature
        self.patch_embed = nn.ModuleList([nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
            groups=channels,
            bias=False,
        ) for i in range(n_heads)])
        self.value_proj = nn.ModuleList([nn.Conv2d(channels, channels, kernel_size=1, bias=True) for i in range(n_heads)])
        self.alpha = nn.Parameter(torch.zeros(n_heads))
        self.log_scale = nn.Parameter(torch.full((n_heads,), math.log(1.0 / temperature)))
        self.n_heads = n_heads
        n_tokens = window_size * window_size
        diag_mask = torch.eye(n_tokens, dtype=torch.bool).unsqueeze(0)
        self.register_buffer("diag_mask", diag_mask, persistent=False)

    def tensor_to_windows(self, x, ws):
        """
        Partitions a 4D spatial feature map into non-overlapping (ws x ws) windows
        formatted as a 3D batch of token matrices for batched matrix multiplication.

        Args:
            x:  Tensor of shape (b, c, hp, wp), where hp and wp are divisible by ws.
            ws: Window side length (e.g., 16 -> 256 tokens per window).

        Returns:
            Tensor of shape (b * nh * nw, ws * ws, c) with row-major token ordering.
        """
        b, c, hp, wp = x.shape
        nh, nw = hp // ws, wp // ws
        return (
            x.view(b, c, nh, ws, nw, ws)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(-1, ws * ws, c)
        )

    def windows_to_tensor(self, win, b, c, hp, wp, ws):
        """
        Inverse of tensor_to_windows: reassembles a 3D stack of window token matrices
        back into a 4D spatial feature map of shape (b, c, hp, wp).
        """
        nh, nw = hp // ws, wp // ws
        return (
            win.view(b, nh, nw, ws, ws, c)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(b, c, hp, wp)
        )

    def compute_one_head_qweights(self, patch_embed, x_in, ws, scale):
        q = F.normalize(patch_embed(x_in), dim=1, eps=1e-6)
        q_win = self.tensor_to_windows(q, ws)
        attn = torch.bmm(q_win, q_win.transpose(1, 2)) * scale
        attn = attn.masked_fill(self.diag_mask, -1e4)
        weights = F.softmax(attn, dim=-1)
        return weights

    def compute_one_head_values(self, value_proj, x_in, ws):
        v = value_proj(x_in)
        v_win = self.tensor_to_windows(v, ws)
        return v_win

    def forward(self, x):
        # establish sizes
        b, c, h, w = x.shape
        ws = self.window_size

        # Step 1: Pad if needed so H and W divide evenly by 16
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h > 0 or pad_w > 0) else x
        _, _, hp, wp = x_in.shape

        # Step 2: create list of q_weights per head
        scales = self.log_scale.exp().clamp(max=100.0) # update scales once per batch
        weights = [self.compute_one_head_qweights(pe, x_in, ws, scale) for pe, scale in zip(self.patch_embed, scales)]

        # Step 3: create list of values per head
        vs_win = [self.compute_one_head_values(vp, x_in, ws) for vp in self.value_proj]

        # Step 4: Blend matching feature payloads per head
        outs = [torch.bmm(w, v) for w, v in zip(weights, vs_win)]

        # Step 5: Blend heads while still in tiled (b * num_win, n_tokens, c) space:
        blended_tiles = sum(a * o for a, o in zip(self.alpha, outs))

        # Step 6: Reconstruct spatial tensor and crop only ONCE:
        out = self.windows_to_tensor(blended_tiles, b, c, hp, wp, ws)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return x + out


class UNet(nn.Module):
    def __init__(self, use_attention):
        _nchannels = 32
        super().__init__()
        self.d1 = DownConv(3, _nchannels, maxpool=False)
        self.d2 = DownConv(_nchannels, _nchannels*2)
        self.u2 = UpConv( _nchannels*2, _nchannels)
        self.u1 = nn.Conv2d(_nchannels, 3, kernel_size=1, stride=1)
        if use_attention:
            self.b1 = nn.Sequential(
                                MultiheadBottleneckPatchAttention(_nchannels*2, window_size=16, n_heads=1),
                                MultiheadBottleneckPatchAttention(_nchannels*2, window_size=16, n_heads=1))
        else:
            self.b1 = Identity()

    def forward(self, x):
        x0 = self.d1(x)
        x1 = self.d2(x0)
        x1 = self.b1(x1)
        X1 = self.u2(x1, x0)
        X0 = self.u1(X1)
        return X0


class L1WithGradientLoss(nn.Module):
    def __init__(self, grad_weight=0.05):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.grad_weight = grad_weight

    def forward(self, pred_res, target_res):
        # primary pixel residual loss
        loss_pixel = self.l1(pred_res, target_res)

        # horizontal and vertical spatial gradients (B, C, H, W)
        # in prediction and target
        pred_dx = pred_res[:, :, :, 1:] - pred_res[:, :, :, :-1]
        pred_dy = pred_res[:, :, 1:, :] - pred_res[:, :, :-1, :]
        target_dx = target_res[:, :, :, 1:] - target_res[:, :, :, :-1]
        target_dy = target_res[:, :, 1:, :] - target_res[:, :, :-1, :]

        # L1 difference between predicted edges and true edges
        loss_grad = self.l1(pred_dx, target_dx) + self.l1(pred_dy, target_dy)

        # weighted L1 and L1 edge loss
        return loss_pixel + self.grad_weight * loss_grad


def get_model(opts):
    model = UNet(opts.attention).to(device=device, dtype=GPU_TORCH_FLOAT_DATATYPE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = L1WithGradientLoss(0.10)
    return model, optimizer, loss_fn

def train_batch(model, data, optimizer, criterion):
    x, y = data
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_BF16):
        _y = model(x)
        loss = criterion(_y, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()

def iterative_back_projection(root_tensor, xp, max_val, alpha=0.5, iterations=4):
    """
    Post-prediction step, ensures bicubic consistency.
    Ensure that the bicubic downscaled version of our
    predicted image matches the original input image as closely as possible
    by incrementally adjusting the predicted image with the downscaled error.
    """
    for _ in range(iterations):
        xp_down = F.interpolate(xp, size=root_tensor.shape[-2:], mode="area")
        err_down = root_tensor - xp_down
        err_up = F.interpolate(err_down, size=xp.shape[-2:], mode="bicubic", align_corners=False)
        xp = torch.clamp(xp + alpha*err_up, 0.0, max_val)
    return xp.round().clamp(min=0.0, max=max_val)

def infer_tiled_simple_with_self_assembly(model, x, core_size=896, margin=64):
    """
    This is only used to create the output image and is done using
    overlapping tiles in order to save memory and speed runtime on
    typical GPUs.

    Steps across base_up in (core_size x core_size) blocks.
    Pads each block by `margin` on all sides before running the U-Net,
    then crops the margin back off and writes the clean core into the output.

    All of this is done on the originally padded input image so that
    we have enough even pixels to not cause odd left over pixel artifacts
    and to make the operations simpler.

    We are padding additionally here just so that we can slice out the core size
    on the edges easily. It likely is possible to skip this if the original padding
    is already as large as the margin + padding (possible since the output target is double the size
    of the original image including padding), but then we would have to slice out the core
    image here instead of at the end of the program, and we still want to do
    iterative_back_propagation() after this. So adding some extra padding here that we
    remove within the function itself is clean and convenient.

    Note that we are still computing a residul image here, compared to the
    bicubic upscaled x. The returned y is added to x after scaling by the caller.
    """
    H, W = x.shape[-2:]

    # Pad the full input image so `margin` fits around the outer edges AND
    # H, W divide evenly into `core_size` blocks (1024 = 896 + 2*64 is a multiple of 8)
    pad_bottom = (core_size - H % core_size) % core_size
    pad_right = (core_size - W % core_size) % core_size
    full_padding = (margin, margin + pad_right, margin, margin + pad_bottom)

    # need to change the pad mode from reflect to replicate
    # when the image is smaller than the padding
    if full_padding[0] < W and full_padding[1] < W and full_padding[2] < H and  full_padding[3] < H:
        padding_mode = "reflect"
    else:
        padding_mode = "replicate"
    padded = F.pad(x, full_padding, mode=padding_mode)

    # initialize destination output to all zeros.
    # note this is the original image size, not the padded image.
    y = torch.zeros_like(x)

    # Walk the output grid in even `core_size` steps
    for v in range(0, H, core_size):
        for h in range(0, W, core_size):
            # Grab the core + 64px margin on all 4 sides -> always (1024 x 1024)
            # note that because of the padding v, h are margin pixels behind the
            # corresponding location in the input image, but we will handle that
            # when we slice out the clean core below...
            tile = padded[:, :, v : v + core_size + 2 * margin, h : h + core_size + 2 * margin]

            # use 2-way (Identity + Transpose) U-Net prediction as a self assembly
            # step, do the 2x calculation here for efficiency so we don't have
            # to repeat all the tiling operations...
            res_id = model(tile)
            res_tr = model(tile.transpose(-2, -1)).transpose(-2, -1)
            tile_res = 0.5 * (res_id + res_tr)

            # Discard the 64px margin, keeping only the clean inner core
            clean_core = tile_res[:, :, margin : margin + core_size, margin : margin + core_size]

            # Paste into the output tensor (clipping slice size on the bottom/right edge)
            out_h = min(core_size, H - v)
            out_w = min(core_size, W - h)
            y[:, :, v : v + out_h, h : h + out_w] = clean_core[:, :, :out_h, :out_w]

    # pixel identical residual image using self-assembly and tiled
    # application of the model...
    return y

def two_way_self_ensemble_with_tiling(x, model):
    yp = infer_tiled_simple_with_self_assembly(model, x)
    return yp

def extract_file_extension(filename):
    return filename.rsplit('.', 1)[1].lower()

def upscale_image_with_deep_learning(input_filepath, output_filepath, opts):
    # initialize fixed seeds before we do anything,
    # so that we get exactly repeatable results for
    # a given image...
    torch.manual_seed(503292)
    random.seed(503292)
    np.random.seed(503292)

    # create the dataset and dataloaders...
    dataset = ScalingDataset(input_filepath, DATASET_SIZE)
    trn_dl = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=SHUFFLE_BATCH)

    # create pytorch objects...
    model, optimizer, criterion = get_model(opts)
    # exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    exp_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=COSINE_ANNEALING_TMAX, eta_min=1e-5)

    # perform training on input image with added noise...
    verbose("Begin training.\n")
    progress_bar(0.01)
    n_epochs = N_EPOCHS
    model.train()
    for ex in range(n_epochs):
            verbose(f"Epoch {ex+1} ")
            training_loss = []

            dataset.update_batch_parameters()
            for bx, data in enumerate(trn_dl, 1):
                verbose('.')
                loss = train_batch(model, data, optimizer, criterion)
                training_loss.append(loss)

            exp_lr_scheduler.step()

            epoch_loss = torch.stack(training_loss).mean().item()
            verbose(f"Mean Training loss: \t{epoch_loss:0.6f}\n")

            # progress for darktable lua script to read
            progress_bar(0.85 * (ex + 1) / n_epochs)

            if epoch_loss < 0.001:
                break
    verbose("\nTraining completed.\n")

    if VERBOSE_FLAG:
        # output results of tuning attention parameters
        # only when in verbose mode...
        for name, param in model.named_parameters():
            if "alpha" in name or "log_scale" in name:
                vals = param.detach().float().cpu().tolist()
                if "log_scale" in name:
                    scales = [round(math.exp(v), 2) for v in vals]
                    verbose(f"{name} -> scale: {scales}")
                else:
                    alphas = [round(v, 4) for v in vals]
                    verbose(f"{name} -> alpha: {alphas}")

    # keep root image
    root_image = dataset.root_image
    max_val = 65535.0 if root_image.dtype == np.uint16 else 255.0
    top, bottom, left, right = 2*dataset.pad_top, 2*dataset.pad_bottom, 2*dataset.pad_left, 2*dataset.pad_right

    # release any GPU memory we can...
    del dataset
    gc.collect()

    # after the model is trained, create the upscaled image
    verbose("Creating super-scaled output image..."); sys.stderr.flush()
    upscale_image = cv2.resize(root_image, dsize=None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # improve the image with the trained model...
    x = np.array(upscale_image)/max_val
    x = torch.tensor(x).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=GPU_TORCH_FLOAT_DATATYPE)

    # advance progress for darktable lua script to read
    progress_bar(0.90)

    model.eval()
    with torch.no_grad():
        yp = two_way_self_ensemble_with_tiling(x, model)
        xp = ((x + (yp/DIFFERENCE_SCALING_FACTOR))*max_val)
        root_tensor =  torch.tensor(np.array(root_image)).permute(2, 0, 1).to(device=device, dtype=GPU_TORCH_FLOAT_DATATYPE)
        xp = iterative_back_projection(root_tensor, xp, max_val, iterations=3)

    verbose("OK.\n")

    # advance progress for darktable lua script to read
    progress_bar(0.95)

    # remove the padding, which is now double in size since the scaling...
    xp = xp[:, :, top : xp.shape[-2] - bottom, left : xp.shape[-1] - right]

    # resize the image if requested...
    if opts.longedge > 0:
        verbose("Scaling output image to requested size..."); sys.stderr.flush()
        h, w = xp.shape[-2:]
        scale = opts.longedge / max(h, w)
        H, W = int(round(scale*h)), int(round(scale*w))
        xp = F.interpolate(xp.cpu(), size=(H, W), mode="area")
        verbose("OK.\n")

    # choose 8 bit or 16 bit output
    # arrange data into cv2.COLOR_BGR format...
    verbose("Writing output image to file..."); sys.stderr.flush()
    if root_image.dtype == np.uint16:
        img_numpy = xp.detach().to(device='cpu', dtype=torch.uint16).squeeze().numpy().transpose(1, 2, 0)
    else:
        img_numpy = xp.detach().to(device='cpu', dtype=torch.uint8).squeeze().numpy().transpose(1, 2, 0)

    # progress for darktable lua script to read
    progress_bar(0.98)

    # data is already arranged in cv2.COLOR_BGR format by the transpose above
    # use high quality settings for supported compression formats
    if extract_file_extension(output_filepath) == 'jpg':
        format_options = [  cv2.IMWRITE_JPEG_QUALITY, 98,
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    else:
        format_options = []
    cv2.imwrite(output_filepath, img_numpy, format_options)
    verbose("OK.\n")
    progress_bar(1.00)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog=sys.argv[0])
    parser.add_argument('-i', '--input', required=True, help='path to input image to upscale')
    parser.add_argument('-o', '--output', required=True, help='path to write 2x upscaled image file')
    parser.add_argument('-le', '--longedge', type=int, default=0, help='long edge dimension to scale the output image')
    parser.add_argument('-attn', '--attention', action='store_true', help='use 2-headed attention, slower, better quality')
    parser.add_argument('-v', '--verbose', action='store_true', help='print detailed progress messages to stderr')
    parser.add_argument('-ps', '--progress', action='store_true', help='progress bar messages for darktable lua integration')
    opts = parser.parse_args(sys.argv[1:])

    # set globals.
    # detect GPU name and device and save as a globals,
    # also determine bfloat16 autocast capability.
    device_name = determine_gpu_device_name()
    device = torch.device(device_name)
    USE_BF16 = supports_bf16_autocast(device_name)
    VERBOSE_FLAG = opts.verbose
    PROGRESS_FLAG = opts.progress
    verbose(f"Found GPU {device} with USE_BF16={USE_BF16}.\n")

    # run aasuperres algorithm and output image...
    upscale_image_with_deep_learning(opts.input, opts.output, opts)
