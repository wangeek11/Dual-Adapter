"""
loss-landscape 可视化
插入原工程零依赖，训练完直接调用 plot_landscape 即可。
"""
import os
import torch
import numpy as np
from torch import nn
from matplotlib import pyplot as plt
from typing import Tuple
import clip


# ----------- 1. 采样方向（仅 adapter） -----------
def sample_direction(model: nn.Module, only_adapter=True):
    vec = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if only_adapter and 'adapter' not in name:
            continue
        vec.append(torch.randn_like(p).view(-1))
    return torch.cat(vec)


# ----------- 2. 1D 插值 -----------
def interpolate_1d(model, base_vec, d_vec, loader, texts, loss_fn, resolution=51, alpha_range=(-1, 1)):
    alpha = np.linspace(*alpha_range, resolution)
    loss_curve = np.zeros(resolution)
    with torch.no_grad():
        for i, a in enumerate(alpha):
            offset = a * d_vec
            idx = 0
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if 'adapter' not in name:
                    continue
                numel = p.numel()
                p.data.copy_(base_vec[idx:idx + numel].view_as(p) + offset[idx:idx + numel].view_as(p))
                idx += numel
            loss_curve[i] = loss_fn(model, loader, texts)
    return alpha, loss_curve


# ----------- 3. 2D 插值 -----------
def interpolate_2d(model, base_vec, d1, d2, loader, texts, loss_fn, resolution=21):
    a = np.linspace(-1, 1, resolution)
    b = np.linspace(-1, 1, resolution)
    surface = np.empty((resolution, resolution))
    with torch.no_grad():
        for i, ai in enumerate(a):
            for j, bj in enumerate(b):
                offset = ai * d1 + bj * d2
                idx = 0
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    if 'adapter' not in name:
                        continue
                    numel = p.numel()
                    p.data.copy_(base_vec[idx:idx + numel].view_as(p) + offset[idx:idx + numel].view_as(p))
                    idx += numel
                surface[i, j] = loss_fn(model, loader, texts)
    return a, b, surface


# ----------- 4. 任务损失（与训练完全一致，仅 CE） -----------
def task_loss(model, loader, texts, logit_scale=100.):
    loss_sum, n = 0., 0
    for images, target in loader:
        images, target = images.cuda(), target.cuda()
        with torch.amp.autocast('cuda', dtype=torch.float16):          # 新 API
            im1, im2 = model.encode_image(images)
            tx1, tx2 = model.encode_text(texts)
            im1, im2 = im1 / im1.norm(dim=-1, keepdim=True), im2 / im2.norm(dim=-1, keepdim=True)
            tx1, tx2 = tx1 / tx1.norm(dim=-1, keepdim=True), tx2 / tx2.norm(dim=-1, keepdim=True)
            logits = model.get_final_distribution(tx1, tx2, im1, im2, texts)
            loss_sum += torch.nn.functional.cross_entropy(logits, target, reduction='sum').item()
            n += logits.size(0)
    return loss_sum / n


# ----------- 5. 主入口 -----------
# ----------- 5. 主入口：双平面热力图版本 -----------
def plot_landscape(run_name: str,
                   model: nn.Module,
                   loader: torch.utils.data.DataLoader,
                   dataset,
                   mode: str = "2d",
                   res: int = 21):
    os.makedirs("surf", exist_ok=True)
    texts = clip.tokenize([dataset.template[0].format(c.replace('_', ' ')) for c in dataset.classnames]).cuda()

    base_vec = torch.cat([p.data.clone().view(-1) for n, p in model.named_parameters()
                          if p.requires_grad and 'adapter' in n])
    d1 = sample_direction(model, only_adapter=True)
    d2 = sample_direction(model, only_adapter=True) if mode == "2d" else None

    if mode == "2d":
        a, b, surf = interpolate_2d(model, base_vec, d1, d2, loader, texts,
                                    lambda m, l, t: task_loss(m, l, t), res)

        # ---- 图 1：损失热力图 ----
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        im1 = ax[0].imshow(surf, cmap='coolwarm', origin='lower',
                   extent=(-1, 1, -1, 1),   # ← 直接写死 [-1,1]
                   aspect='auto')
        ax[0].set_xlabel("α"); ax[0].set_ylabel("β")
        ax[0].set_title("Loss Landscape")
        plt.colorbar(im1, ax=ax[0], shrink=0.8)

        # ---- 图 2：梯度范数热力图（近似 sharpness） ----
        gy, gx = np.gradient(surf)          # 简单图像梯度
        sharp_map = np.sqrt(gx**2 + gy**2)
        im2 = ax[1].imshow(sharp_map, cmap='plasma', origin='lower',
                   extent=(-1, 1, -1, 1),   # ← 同上
                   aspect='auto')
        ax[1].set_xlabel("α"); ax[1].set_ylabel("β")
        ax[1].set_title("Sharpness (‖∇L‖)")
        plt.colorbar(im2, ax=ax[1], shrink=0.8)

        plt.tight_layout()
        plt.savefig(f"surf/{run_name}_2dflat.png", dpi=300)
        plt.close()

        # 终端打印全局 sharpness
        sharp = (surf.max() - surf.min()) / (abs(surf).mean() + 1e-8)
        print(f"[{run_name}] 2D sharpness = {sharp:.4f}")

    # 恢复原始参数
    idx = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad: continue
            if 'adapter' not in name: continue
            numel = p.numel()
            p.data.copy_(base_vec[idx:idx + numel].view_as(p))
            idx += numel