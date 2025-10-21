import torch
import torch.nn.functional as F

from utils import *
from alignlib import *

from loralib.utils import Adapter, lora_state_dict, save_lora, load_lora
from loralib import layers as lora_layers

from torch.autograd import Function

import matplotlib.pyplot as plt
import os
import csv
from tqdm import tqdm
import time

from typing import List

import pdb
from landscape import plot_landscape


def evaluate_lora(args, clip_model, loader, dataset):

    clip_model.eval()
    with torch.no_grad():
        template = dataset.template[0] 
        texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            texts = clip.tokenize(texts).cuda(args.gpu)

            class_embeddings_1, class_embeddings_2 = clip_model.encode_text(texts)
        text_features_1 = class_embeddings_1/class_embeddings_1.norm(dim=-1, keepdim=True)
        text_features_2 = class_embeddings_2/class_embeddings_2.norm(dim=-1, keepdim=True)

    acc = 0.
    tot_samples = 0
    with torch.no_grad():
        for i, (images, target) in enumerate(loader):
            images, target = images.cuda(args.gpu), target.cuda(args.gpu)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):

                image_features_1, image_features_2 = clip_model.encode_image(images)
            image_features_1 = image_features_1/image_features_1.norm(dim=-1, keepdim=True)
            image_features_2 = image_features_2/image_features_2.norm(dim=-1, keepdim=True)
            
            final_distribution = clip_model.get_final_distribution(text_features_1, text_features_2, image_features_1, image_features_2, texts)

            acc += cls_acc(final_distribution, target) * len(final_distribution)  #平均再计算
            tot_samples += len(final_distribution)
    acc /= tot_samples

    return acc


class Output_consistant(nn.Module):
    def __init__(self):
        super(Output_consistant, self).__init__()

    def forward(self, cosine_similarity_1, cosine_similarity_2):
        loss_out = torch.sum((cosine_similarity_1 - cosine_similarity_2) ** 2) / (32 * 100)
        return loss_out

import torch
import torch.nn as nn

# class Output_consistant(nn.Module):
#     def __init__(self, eps=1e-8, temperature=1.0):
#         super(Output_consistant, self).__init__()
#         self.eps = eps          # 数值保护
#         self.tau = temperature  # 控制“陡峭”程度，越大越平缓

#     def forward(self, cosine_similarity_1, cosine_similarity_2):
#         """
#         输入：
#             cosine_similarity_1/2: 已归一化的概率分布，任意相同 shape
#         返回：
#             可导的相似度 loss，越大越相似，范围 (0, 1]
#         """
#         P = cosine_similarity_1.clamp_min(self.eps)
#         Q = cosine_similarity_2.clamp_min(self.eps)

#         # 对称 KL
#         kl_pq = (P * (P / Q).log()).sum()
#         kl_qp = (Q * (Q / P).log()).sum()
#         sym_kl = 0.5 * (kl_pq + kl_qp)

#         # 把“越小越相似”翻转成“越大越相似”，同时压到 (0,1]
#         sim_loss = (-sym_kl / self.tau).exp()
#         return sim_loss

import torch
import torch.nn as nn

class KL(nn.Module):
    def __init__(self, eps=1e-8):
        super(KL, self).__init__()
        self.eps = eps          # 数值稳定常数

    def forward(self, cosine_similarity_1, cosine_similarity_2):
        """
        输入：
            cosine_similarity_1/2: 已归一化的概率分布，shape 任意，但两者相同
        返回：
            对称 KL 散度，标量
        """
        P = cosine_similarity_1
        Q = cosine_similarity_2
        
        # 数值保护
        P = P.clamp_min(self.eps)
        Q = Q.clamp_min(self.eps)

        kl_pq = torch.sum(P * torch.log(P / Q))
        kl_qp = torch.sum(Q * torch.log(Q / P))

        sym_kl = 0.5 * (kl_pq + kl_qp)

        # 如果仍想保持与原代码相同的“平均到样本维度”风格，可再除元素数
        # 例如原代码除以 32*100，这里保留同样行为：
        loss_out = sym_kl / (32 * 100)
        return loss_out

import torch
import torch.nn.functional as F

def cosine_loss(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # 1. 展平最后两维 -> (..., H*W)
    x = x.flatten(start_dim=-2)
    y = y.flatten(start_dim=-2)

    # 2. L2 归一化
    x_norm = F.normalize(x, p=2, dim=-1, eps=eps)   # (..., H*W)
    y_norm = F.normalize(y, p=2, dim=-1, eps=eps)

    # 3. 逐样本求 cosine 相似度
    cos_sim = (x_norm * y_norm).sum(dim=-1)         # (...)

    # 4. 转损失
    return -cos_sim.mean()

import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F

def cka_distance_loss(x: torch.Tensor,
                      y: torch.Tensor,
                      debias: bool = True,
                      eps: float = 1e-8) -> torch.Tensor:
    """
    可导的 CKA 距离损失：  loss = 1 - CKA(x, y)
    兼容 1-D 参数向量（自动 reshape 成 [D, 1]）与 ≥2-D 特征图
    越小表示 x 与 y 越不相似（多样性越大）
    """
    # ---------- 维度兼容性处理 ----------
    if x.ndim == 1:
        x = x.view(-1, 1)          # [D] -> [D, 1]
    if y.ndim == 1:
        y = y.view(-1, 1)

    # ---------- 1. 展平最后两维 -> (..., C, N) ----------
    x = x.flatten(start_dim=-2)                 # (..., C, N)
    y = y.flatten(start_dim=-2)

    # ---------- 2. 转置成 (..., N, C) 符合 CKA 惯例 ----------
    x = x.transpose(-1, -2)                     # (..., N, C)
    y = y.transpose(-1, -2)

    # ---------- 3. 中心化 ----------
    x = x - x.mean(dim=-2, keepdim=True)
    y = y - y.mean(dim=-2, keepdim=True)

    # ---------- 4. Gram 矩阵 ----------
    gram_x = torch.matmul(x, x.transpose(-1, -2))  # (..., N, N)
    gram_y = torch.matmul(y, y.transpose(-1, -2))

    # ---------- 5. 无偏估计（可选） ----------
    if debias:
        n = gram_x.shape[-1]
        mask = 1 - torch.eye(n, device=x.device, dtype=x.dtype)
        gram_x = gram_x * mask
        gram_y = gram_y * mask
        gram_x = gram_x / (n - 1)
        gram_y = gram_y / (n - 1)

    # ---------- 6. 展平成向量 ----------
    gram_x_vec = gram_x.flatten(start_dim=-2)      # (..., N^2)
    gram_y_vec = gram_y.flatten(start_dim=-2)

    # ---------- 7. HSIC ----------
    hsic = (gram_x_vec * gram_y_vec).sum(dim=-1)   # (...)

    # ---------- 8. 各自范数 ----------
    norm_x = torch.sqrt((gram_x_vec * gram_x_vec).sum(dim=-1).clamp_min(eps))
    norm_y = torch.sqrt((gram_y_vec * gram_y_vec).sum(dim=-1).clamp_min(eps))

    # ---------- 9. CKA 与距离 ----------
    cka = hsic / (norm_x * norm_y + eps)
    return cka.mean()

class RelativeEuclideanDistanceLoss(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(RelativeEuclideanDistanceLoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, A, B):
        # 检查输入张量的维度
        if A.dim() == 2:
            # 如果是二维张量，直接在最后一维计算 L2 范数
            norm_A = torch.norm(A, p=2, dim=1)
            norm_B = torch.norm(B, p=2, dim=1)
            norm_diff = torch.norm(A - B, p=2, dim=1)
        elif A.dim() == 3:
            # 如果是三维张量，在最后两维计算 L2 范数
            norm_A = torch.norm(A, p=2, dim=(1, 2))
            norm_B = torch.norm(B, p=2, dim=(1, 2))
            norm_diff = torch.norm(A - B, p=2, dim=(1, 2))
        else:
            raise ValueError("Input tensors must be 2D or 3D.")

        # 计算相对欧氏距离损失
        loss = norm_diff / (norm_A + norm_B + self.epsilon)

        # loss = torch.sigmoid(loss)
        # 返回损失的平均值
        return loss.mean()


# 1. 保存 LoRA 权重（仅保存可训练部分）
def save_lora_checkpoint(clip_model, save_path: str):
    """只保存 requires_grad=True 的 LoRA 参数以及 final 融合权重"""
    ckpt = {}
    for name, param in clip_model.named_parameters():
        if param.requires_grad:
            ckpt[name] = param.data.cpu()
    torch.save(ckpt, save_path)
    print(f"[SAVE] LoRA checkpoint -> {save_path}")


# 2. 对保存的权重做扰动后重新加载
def perturb_and_reload(clip_model, save_path: str, noise_std: float = 1e-3):
    """对刚才保存的权重施加高斯扰动后再加载回模型"""
    ckpt = torch.load(save_path, map_location="cpu")
    perturbed = {}
    for k, v in ckpt.items():
        noise = torch.randn_like(v) * noise_std
        perturbed[k] = v + noise
    clip_model.load_state_dict(perturbed, strict=False)
    print(f"[PERTURB] 加入高斯扰动 std={noise_std} 并重新加载权重")


# 3. 快速验证函数（与 evaluate_lora 相同，但只返回准确率）
def quick_eval(args, clip_model, loader, dataset):
    clip_model.eval()
    # -------------- 统一半精度 --------------
    clip_model.half()                       # 全部参数→fp16
    texts = clip.tokenize(
        [dataset.template[0].format(c.replace("_", " ")) 
         for c in dataset.classnames]
    ).cuda(args.gpu)

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        text_feat1, text_feat2 = clip_model.encode_text(texts)
        text_feat1 /= text_feat1.norm(dim=-1, keepdim=True)
        text_feat2 /= text_feat2.norm(dim=-1, keepdim=True)

        correct = total = 0
        for imgs, tgt in loader:
            imgs, tgt = imgs.cuda(args.gpu), tgt.cuda(args.gpu)
            img_feat1, img_feat2 = clip_model.encode_image(imgs)
            img_feat1 /= img_feat1.norm(dim=-1, keepdim=True)
            img_feat2 /= img_feat2.norm(dim=-1, keepdim=True)
            logits = clip_model.get_final_distribution(
                text_feat1, text_feat2, img_feat1, img_feat2, texts
            )
            correct += (logits.argmax(1) == tgt).sum().item()
            total += tgt.size(0)

    # -------------- 恢复单精度 --------------
    clip_model.float()                      # 参数→fp32，保证后续训练不出错
    return correct / total * 100

def align_on_error(logits_a, logits_b, target, tau=1.0):
    """
    仅对两条路径预测不一致或任一错误的样本做输出分布对齐。
    输入：
        logits_a, logits_b: [B, C]  两条路径的 logits
        target: [B]  真实标签
        tau: 温度系数，默认 1.0（可改成你用的 logit_scale）
    返回：
        标量 loss；若 batch 中无错误样本则返回 0
    """
    with torch.no_grad():
        pred_a = logits_a.argmax(1)
        pred_b = logits_b.argmax(1)
        # 掩码：任一错误 → 需要对齐
        mask = (pred_a != target) | (pred_b != target)   # [B]

    if mask.sum() == 0:          # 全部正确且一致
        return torch.tensor(0., device=logits_a.device, requires_grad=True)

    # 只对掩码样本计算概率
    prob_a = F.softmax(logits_a[mask] / tau, dim=1)     # [M, C]
    prob_b = F.softmax(logits_b[mask] / tau, dim=1)     # [M, C]

    # cosine 距离作为对齐目标（1-cos）
    cos_sim = F.cosine_similarity(prob_a, prob_b, dim=1)  # [M]
    loss_align = (1 - cos_sim).mean()
    return loss_align

@torch.no_grad()
def effective_rank_single_matrix(tensor, tol=1e-12):
    """
    输入：一个 ≥2D 的 tensor (d1,d2,...,dk)
    输出：把 tensor 拉成 2D 矩阵 (d1, d2*...*dk) 后的有效秩
    """
    if tensor.dim() < 2:
        return 0.0
    mat = tensor.detach().double().view(tensor.size(0), -1)  # [d1, N]
    _, S, _ = torch.svd(mat)
    S = S.cpu().numpy()
    S = S[S > tol]
    if S.sum() == 0:
        return 0.0
    S = S / S.sum()
    entropy = -np.sum(S * np.log(S + 1e-16))
    return float(np.exp(entropy))

@torch.no_grad()
def save_layerwise_eff_rank_txt(model, txt_path):
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("--------------------------------------------------\n")
        f.write("layer-wise effective rank & trainable param count\n")
        f.write("--------------------------------------------------\n")
        total_params = 0
        for name, p in model.named_parameters():
            if p.requires_grad and p.dim() >= 2:
                n = p.numel()
                er = effective_rank_single_matrix(p)
                total_params += n
                f.write(f"{name:<60} | params={n:>8} | eff-rank={er:>7.3f}\n")

        # ===== 修复：把整体参数 reshape 成方阵算有效秩 =====
        vec = torch.cat([p.detach().view(-1) for p in model.parameters()
                         if p.requires_grad]).double()
        n = vec.numel()
        d1 = int(n**0.5)               # 最接近的方阵边长
        d2 = n // d1
        mat = vec[:d1*d2].view(d1, d2)  # 截断成矩形
        _, S, _ = torch.svd(mat)
        S = S.cpu().numpy()
        S = S[S > 0]
        if S.sum() > 0:
            S /= S.sum()
            entropy = -np.sum(S * np.log(S + 1e-16))
            total_er = float(np.exp(entropy))
        else:
            total_er = 0.0
        # =====================================================
        f.write("--------------------------------------------------\n")
        f.write(f"Total trainable params : {total_params}\n")
        f.write(f"Total effective rank   : {total_er:.3f}\n")
        f.write("--------------------------------------------------\n")

def effective_params_lowrank(tensor, energy=0.99, tol=1e-12):
    """
    输入：≥2D tensor
    输出：按 energy 能量截断的低秩近似所需参数数量  r*(m+n)
    """
    if tensor.dim() < 2:
        return 0, 0
    mat = tensor.detach().double().view(tensor.size(0), -1)  # [m, n]
    m, n = mat.shape
    _, S, _ = torch.svd(mat)
    S = S.cpu().numpy()
    S = S[S > tol]
    if S.size == 0:
        return 0, 0
    total2 = (S ** 2).sum()
    cum2 = np.cumsum(S ** 2)
    r = int((cum2 >= energy * total2).argmax()) + 1
    eff_params = r * (m + n)
    return int(r), int(eff_params)

@torch.no_grad()
def save_eff_rank_txt_only(model, txt_path):
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("--------------------------------------------------\n")
        f.write("layer-wise effective rank & effective param count\n")
        f.write("--------------------------------------------------\n")

        total_real = 0
        total_eff  = 0

        for name, p in model.named_parameters():
            if p.requires_grad and p.dim() >= 2:
                real = p.numel()
                er   = effective_rank_single_matrix(p)
                r, eff = effective_params_lowrank(p, energy=0.99)
                total_real += real
                total_eff  += eff
                f.write(f"{name:<60} | real={real:>8} | eff-rank={er:>7.3f} | r={r:>4} | eff-params={eff:>8}\n")

        # 全局有效秩（方阵版）
        vec = torch.cat([p.detach().view(-1) for p in model.parameters() if p.requires_grad]).double()
        n = vec.numel()
        d1, d2 = int(n**0.5), n // int(n**0.5)
        mat = vec[:d1*d2].view(d1, d2)
        _, S, _ = torch.svd(mat)
        S = S.cpu().numpy()
        S = S[S > 0]
        global_er = float(np.exp(-np.sum(S/S.sum()*np.log(S/S.sum()+1e-16)))) if S.sum() else 0.0

        f.write("--------------------------------------------------\n")
        f.write(f"Total real  params     : {total_real}\n")
        f.write(f"Total eff   params(99%): {total_eff}\n")
        f.write(f"Total effective rank   : {global_er:.3f}\n")
        f.write("--------------------------------------------------\n")

def run_lora(args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader):

    VALIDATION = False
    
    # Textual features
    print("\nGetting textual features as CLIP's classifier.")
    textual_features = clip_classifier(dataset.classnames, dataset.template, clip_model, args)

    # clip_model = create_custom_clip_model(clip_model)

    # Pre-load val features
    print("\nLoading visual features and labels from val set.")
    val_features, val_labels = pre_load_features(clip_model, val_loader)

    # Pre-load test features
    print("\nLoading visual features and labels from test set.")
    test_features, test_labels = pre_load_features(clip_model, test_loader)
    
    test_features = test_features.cuda(args.gpu)
    test_labels = test_labels.cuda(args.gpu)
    
    val_features = val_features.cuda(args.gpu)
    val_labels = val_labels.cuda(args.gpu)
    
    # Zero-shot CLIP
    clip_logits = logit_scale * test_features @ textual_features
    zs_acc = cls_acc(clip_logits, test_labels)
    print("\n**** Zero-shot CLIP's test accuracy: {:.2f}. ****\n".format(zs_acc))
    
    test_features = test_features.cpu()
    test_labels = test_labels.cpu()

    trainable_params_count = 0

    # 设置adapter层可训练
    for name, param in clip_model.named_parameters():
        if 'adapter' in name:
            param.requires_grad = True
            trainable_params_count += param.numel()
        else:
            param.requires_grad = False
    clip_model = clip_model.cuda(args.gpu)

    clip_model.final_text1_weights.requires_grad = True
    clip_model.final_text2_weights.requires_grad = True
    clip_model.final_image1_weights.requires_grad = True
    clip_model.final_image2_weights.requires_grad = True
    
    clip_model.weight_factor_cosine.requires_grad = True
    clip_model.weight_factor_out.requires_grad = True
    

    print(f"Number of trainable parameters: {trainable_params_count}")


    total_iters = args.n_iters * len(train_loader)
    # total_iters = args.n_iters * args.shots
    # total_iters = 200
    
    trainable_params = [p for p in clip_model.parameters() if p.requires_grad]

    for param in trainable_params:
        param.data = param.data.to(torch.float32)
    optimizer = torch.optim.AdamW(trainable_params, weight_decay=args.weight_decay, betas=(args.b1, args.b2), lr=args.lr) #lr=args.lr lr=1e-7
    # optimizer = CautiousAdamW(trainable_params, lr=1e-7, weight_decay=args.weight_decay, betas=(args.b1, args.b2))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iters, eta_min=1e-6)


    best_acc_val, best_acc_test = 0., 0.
    best_epoch_val = 0
    
    # training LoRA
    scaler = torch.cuda.amp.GradScaler()
    count_iters = 0
    finish = False

    # 初始化损失记录列表
    loss_ce_list = []  # 交叉熵损失
    loss_rer_list = []  # 相对欧几里得距离损失
    loss_acc_diff_list = []  # 准确率差值损失
    loss_total_list = []  # 总损失
    
    best_acc = 0.0
    best_count_iters = 0
    best_time = 0.0
    
    while count_iters < total_iters:

        clip_model.train()
        acc_train = 0
        tot_samples = 0
        loss_epoch = 0.
        coral_epoch = 0
        if args.encoder == 'vision': 
            text_features = textual_features.t().half()
        for i, (images, target) in enumerate(train_loader):
            
            template = dataset.template[0]
            texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
            images, target = images.cuda(args.gpu), target.cuda(args.gpu)
            if args.encoder == 'text' or args.encoder == 'both':
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    texts = clip.tokenize(texts).cuda(args.gpu)

                    text_features_1, text_features_2 = clip_model.encode_text(texts)
                    text_features_1 = text_features_1/text_features_1.norm(dim=-1, keepdim=True)
                    text_features_2 = text_features_2/text_features_2.norm(dim=-1, keepdim=True)

            else:
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        texts = clip.tokenize(texts).cuda(args.gpu)
                        
                        text_features_1, text_features_2 = clip_model.encode_text(texts)
                        text_features_1 = text_features_1/text_features_1.norm(dim=-1, keepdim=True)
                        text_features_2 = text_features_2/text_features_2.norm(dim=-1, keepdim=True)

            if args.encoder == 'vision' or args.encoder == 'both':
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):

                    image_features_1, image_features_2 = clip_model.encode_image(images)

            else:
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):

                        image_features_1, image_features_2 = clip_model.encode_image(images)

            # with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):

                image_features_1 = image_features_1/image_features_1.norm(dim=-1, keepdim=True)
                image_features_2 = image_features_2/image_features_2.norm(dim=-1, keepdim=True)


            
            final_distribution = clip_model.get_final_distribution(text_features_1, text_features_2, image_features_1, image_features_2, texts)
            one_distribution = 100 * image_features_1 @ text_features_1.t()
            two_distribution = 100 * image_features_2 @ text_features_2.t()

            visual_adapter_1_down_project_weights = None
            visual_adapter_1_down_project_biases = None
            visual_adapter_1_up_project_weights = None
            visual_adapter_1_up_project_biases = None
            
            visual_adapter_2_down_project_weights = None
            visual_adapter_2_down_project_biases = None
            visual_adapter_2_up_project_weights = None
            visual_adapter_2_up_project_biases = None

            transformer_adapter_1_down_project_weights = None
            transformer_adapter_1_down_project_biases = None
            transformer_adapter_1_up_project_weights = None
            transformer_adapter_1_up_project_biases = None

            transformer_adapter_2_down_project_weights = None
            transformer_adapter_2_down_project_biases = None
            transformer_adapter_2_up_project_weights = None
            transformer_adapter_2_up_project_biases = None

            # 遍历模型的参数
            for name, param in clip_model.named_parameters():
                if "visual" in name:
                    if "adapter_1" in name:
                        if "down_project.weight" in name:
                            visual_adapter_1_down_project_weights = param if visual_adapter_1_down_project_weights is None else torch.cat((visual_adapter_1_down_project_weights, param), dim=0)
                        elif "down_project.bias" in name:
                            visual_adapter_1_down_project_biases = param if visual_adapter_1_down_project_biases is None else torch.cat((visual_adapter_1_down_project_biases, param), dim=0)
                        elif "up_project.weight" in name:
                            visual_adapter_1_up_project_weights = param if visual_adapter_1_up_project_weights is None else torch.cat((visual_adapter_1_up_project_weights, param), dim=0)
                        elif "up_project.bias" in name:
                            visual_adapter_1_up_project_biases = param if visual_adapter_1_up_project_biases is None else torch.cat((visual_adapter_1_up_project_biases, param), dim=0)
                    elif "adapter_2" in name:
                        if "down_project.weight" in name:
                            visual_adapter_2_down_project_weights = param if visual_adapter_2_down_project_weights is None else torch.cat((visual_adapter_2_down_project_weights, param), dim=0)
                        elif "down_project.bias" in name:
                            visual_adapter_2_down_project_biases = param if visual_adapter_2_down_project_biases is None else torch.cat((visual_adapter_2_down_project_biases, param), dim=0)
                        elif "up_project.weight" in name:
                            visual_adapter_2_up_project_weights = param if visual_adapter_2_up_project_weights is None else torch.cat((visual_adapter_2_up_project_weights, param), dim=0)
                        elif "up_project.bias" in name:
                            visual_adapter_2_up_project_biases = param if visual_adapter_2_up_project_biases is None else torch.cat((visual_adapter_2_up_project_biases, param), dim=0)
                elif "transformer" in name:
                    if "adapter_1" in name:
                        if "down_project.weight" in name:
                            transformer_adapter_1_down_project_weights = param if transformer_adapter_1_down_project_weights is None else torch.cat((transformer_adapter_1_down_project_weights, param), dim=0)
                        elif "down_project.bias" in name:
                            transformer_adapter_1_down_project_biases = param if transformer_adapter_1_down_project_biases is None else torch.cat((transformer_adapter_1_down_project_biases, param), dim=0)
                        elif "up_project.weight" in name:
                            transformer_adapter_1_up_project_weights = param if transformer_adapter_1_up_project_weights is None else torch.cat((transformer_adapter_1_up_project_weights, param), dim=0)
                        elif "up_project.bias" in name:
                            transformer_adapter_1_up_project_biases = param if transformer_adapter_1_up_project_biases is None else torch.cat((transformer_adapter_1_up_project_biases, param), dim=0)
                    elif "adapter_2" in name:
                        if "down_project.weight" in name:
                            transformer_adapter_2_down_project_weights = param if transformer_adapter_2_down_project_weights is None else torch.cat((transformer_adapter_2_down_project_weights, param), dim=0)
                        elif "down_project.bias" in name:
                            transformer_adapter_2_down_project_biases = param if transformer_adapter_2_down_project_biases is None else torch.cat((transformer_adapter_2_down_project_biases, param), dim=0)
                        elif "up_project.weight" in name:
                            transformer_adapter_2_up_project_weights = param if transformer_adapter_2_up_project_weights is None else torch.cat((transformer_adapter_2_up_project_weights, param), dim=0)
                        elif "up_project.bias" in name:
                            transformer_adapter_2_up_project_biases = param if transformer_adapter_2_up_project_biases is None else torch.cat((transformer_adapter_2_up_project_biases, param), dim=0)

            # 最终的参数
            _, w_last_dim = visual_adapter_1_down_project_weights.size()

            visual_adapter_1_down_project_weights = visual_adapter_1_down_project_weights.reshape(12, -1, w_last_dim)
            visual_adapter_1_down_project_biases = visual_adapter_1_down_project_biases.reshape(12, -1)
            visual_adapter_1_up_project_weights = visual_adapter_1_up_project_weights.reshape(12, -1, w_last_dim)
            visual_adapter_1_up_project_biases = visual_adapter_1_up_project_biases.reshape(12, -1)

            visual_adapter_2_down_project_weights = visual_adapter_2_down_project_weights.reshape(12, -1, w_last_dim)
            visual_adapter_2_down_project_biases = visual_adapter_2_down_project_biases.reshape(12, -1)
            visual_adapter_2_up_project_weights = visual_adapter_2_up_project_weights.reshape(12, -1, w_last_dim)
            visual_adapter_2_up_project_biases = visual_adapter_2_up_project_biases.reshape(12, -1)

            _, w_last_dim = transformer_adapter_1_down_project_weights.size()
            transformer_adapter_1_down_project_weights = transformer_adapter_1_down_project_weights.reshape(12, -1, w_last_dim)
            transformer_adapter_1_down_project_biases = transformer_adapter_1_down_project_biases.reshape(12, -1)
            transformer_adapter_1_up_project_weights = transformer_adapter_1_up_project_weights.reshape(12, -1, w_last_dim)
            transformer_adapter_1_up_project_biases = transformer_adapter_1_up_project_biases.reshape(12, -1)

            transformer_adapter_2_down_project_weights = transformer_adapter_2_down_project_weights.reshape(12, -1, w_last_dim)
            transformer_adapter_2_down_project_biases = transformer_adapter_2_down_project_biases.reshape(12, -1)
            transformer_adapter_2_up_project_weights = transformer_adapter_2_up_project_weights.reshape(12, -1, w_last_dim)
            transformer_adapter_2_up_project_biases = transformer_adapter_2_up_project_biases.reshape(12, -1)
            
            loss_con = F.cross_entropy(final_distribution, target)
            # loss_con += F.cross_entropy(one_distribution, target)
            # loss_con += F.cross_entropy(two_distribution, target)

            # loss_consine_fn = RelativeEuclideanDistanceLoss()
            
            loss_consine = (cka_distance_loss(visual_adapter_1_down_project_weights, visual_adapter_2_down_project_weights) + 
                            cka_distance_loss(visual_adapter_1_up_project_weights, visual_adapter_2_up_project_weights) + 
                            cka_distance_loss(transformer_adapter_1_down_project_weights, transformer_adapter_2_down_project_weights) + 
                            cka_distance_loss(transformer_adapter_1_up_project_weights, transformer_adapter_2_up_project_weights)) / 8
            

            # loss_consine += (cka_distance_loss(visual_adapter_1_down_project_biases, visual_adapter_2_down_project_biases) + 
            #                  cka_distance_loss(visual_adapter_1_up_project_biases, visual_adapter_2_up_project_biases) + 
            #                  cka_distance_loss(transformer_adapter_1_down_project_biases, transformer_adapter_2_down_project_biases) + 
            #                  cka_distance_loss(transformer_adapter_1_up_project_biases, transformer_adapter_2_up_project_biases)) / 8

            loss_out_fn = KL() # temperature=2.0
            loss_out = loss_out_fn(logit_scale * image_features_1 @ text_features_1.t(), logit_scale * image_features_2 @ text_features_2.t())

            # # 计算两条路径的 logits
            # logits_a = logit_scale * image_features_1 @ text_features_1.t()   # [B, C]
            # logits_b = logit_scale * image_features_2 @ text_features_2.t()   # [B, C]
            # # 仅对齐错误样本
            # loss_out = align_on_error(logits_a, logits_b, target, tau=1.0)    # 温度可调
            # #/* ===== 新增：打印验证 ===== */
            # with torch.no_grad():
            #     mask = (logits_a.argmax(1) != target) | (logits_b.argmax(1) != target)
            #     print(f"[align] 有效样本数 {mask.sum().item()}/{images.size(0)}")
            # #/* ========================= */

            del image_features_1, image_features_2, text_features_1, text_features_2                               
            torch.cuda.empty_cache()     

            weight_factor = args.weight_factor
            
            loss = loss_con + weight_factor * loss_consine + weight_factor * loss_out  

            # 记录损失值
            loss_ce_list.append(loss_con.item())
            loss_rer_list.append(loss_consine.item())
            loss_acc_diff_list.append(loss_out.item())
            loss_total_list.append(loss.item())

            acc_train += cls_acc(final_distribution, target) * target.shape[0] #平均再计算

            loss_epoch += loss.item() * target.shape[0]


            tot_samples += target.shape[0]

            optimizer.zero_grad()

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

            scheduler.step()
            
            count_iters += 1

            
            
            if count_iters < total_iters:
                acc_train /= tot_samples
                loss_epoch /= tot_samples
                # coral_epoch /= tot_samples

                current_lr = scheduler.get_last_lr()[0]

                print('LR: {:.6f}, Acc: {:.4f}, Loss: {:.4f}' .format(current_lr, acc_train, loss_epoch))
                
            # if count_iters % 20 == 0:
            #     acc_test = evaluate_lora(args, clip_model, test_loader, dataset)
            #     print("**** Final test accuracy: {:.2f}. ****\n".format(acc_test))
                
            #     if acc_test > best_acc :
            #         best_acc = acc_test
            #         best_count_iters = count_iters

            
        # Eval
        if VALIDATION:
            clip_model.eval()
            acc_val = evaluate_lora(args, clip_model, val_loader, dataset)
            print("**** Val accuracy: {:.2f}. ****\n".format(acc_val))
        
    
    last_test = evaluate_lora(args, clip_model, test_loader, dataset)
    print("**** Final test accuracy: {:.2f}. ****\n".format(last_test))
    
    # txt_file = f"{args.result_output_dir}/{args.dataset}_{args.shots}shot_eff_rank_only_loss_con.txt"
    # save_layerwise_eff_rank_txt(clip_model, txt_file)
    # print(f"[INFO] 有效秩统计已保存至:\n  TXT: {txt_file}")
    
    txt_path = f"results/{args.dataset}_{args.shots}shot_eff_rank_only_loss_con.txt"
    save_eff_rank_txt_only(clip_model, txt_path)
    print(f"[INFO] 有效秩/参数统计已写入 {txt_path}")

    save_dir = os.path.join(args.result_output_dir, "images")
    os.makedirs(save_dir, exist_ok=True)
    filename = os.path.join(save_dir, f"loss_curves_{args.dataset}_shots_{args.shots}.png")
    plt.figure(figsize=(12, 8))
    plt.plot(loss_ce_list, label='Cross-Entropy Loss')
    plt.plot(loss_rer_list, label='PDl Loss')
    plt.plot(loss_acc_diff_list, label='output consistant Loss')
    plt.plot(loss_total_list, label='Total Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Loss Curves During Training')
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    print(f"Loss curves saved as {filename}")
    # 保存图像
    plt.savefig(filename)  # 保存图像
    print(f"Loss curves saved as {filename}")

    file_path = args.result_output_dir
    file_name = f"dataset:{args.dataset}_seeds:{args.seed}_lr:{args.lr}_weight_factor:{args.weight_factor}_weight_decay:{args.weight_decay}_acc.csv"
      # 获取文件夹路径
    folder_path = os.path.dirname(file_path + file_name)
    # 如果文件夹不存在，则创建
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        
    # ========== 1. 训练结束，保存原始 LoRA 权重 ==========
    ckpt_path = os.path.join(args.result_output_dir, '/model/', f"lora_ckpt_{args.dataset}_{args.shots}shots.pth")
    os.makedirs(args.result_output_dir, exist_ok=True)
    save_lora_checkpoint(clip_model, ckpt_path)
    # ========== 2. 记录原始最终测试准确率 ==========
    clean_acc = last_test
    print(f"[CLEAN] 原始最终测试准确率: {clean_acc:.2f}")
    # ========== 3. 扰动实验 ==========
    noise_levels = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    perturb_deltas = {}
    for std in noise_levels:
        perturb_and_reload(clip_model, ckpt_path, noise_std=std)
        perturbed_acc = quick_eval(args, clip_model, test_loader, dataset)
        perturb_deltas[f"perturb_{std}"] = perturbed_acc - clean_acc

    # ========== 4. 构造单行结果（含扰动） ==========
    result_data = {
        "Dataset": args.dataset,
        "Shots": args.shots,
        "Seed": args.seed,
        "last_test_accuracy": last_test,
        "best_count_iters": best_count_iters,
        "best test accuracy": best_acc,
        **{f"perturb_{std}": perturb_deltas[f"perturb_{std}"]
           for std in noise_levels}     # 把 5 个 Δ 展开进来
    }

    # ========== 5. 写 CSV ==========
    fieldnames = ["Dataset", "Shots", "Seed",
                  "last_test_accuracy", "best_count_iters", "best test accuracy"] + \
                 [f"perturb_{std}" for std in noise_levels]

    csv_path = os.path.join(file_path, file_name)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result_data)
    return
            
    
            
