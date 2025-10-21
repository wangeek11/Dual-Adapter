#!/usr/bin/env python3
# --------------  eval_imagenet.py  --------------
import argparse
import clip
import torch
from datasets import build_dataset
from datasets.utils import build_data_loader

from utils import *
from alignlib import *

def evaluate_lora(args, clip_model, loader, dataset):
    clip_model.eval()
    with torch.no_grad():
        template = dataset.template[0]
        texts = [template.format(c.replace('_', ' ')) for c in dataset.classnames]
        texts = clip.tokenize(texts).cuda(args.gpu)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            text_feat1, text_feat2 = clip_model.encode_text(texts)
        text_feat1 /= text_feat1.norm(dim=-1, keepdim=True)
        text_feat2 /= text_feat2.norm(dim=-1, keepdim=True)

    acc, tot = 0., 0
    for batch in loader:                    # 先不拆包
        # ===== 兼容两种格式 =====
        if isinstance(batch, dict):         # 老格式：{'image': ..., 'label': ...}
            images = batch['image']
            target = batch['label']
        else:                               # 新格式：(images, target)
            images, target = batch
        # =========================
        images = images.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)

        with torch.cuda.amp.autocast(dtype=torch.float16):
            img_feat1, img_feat2 = clip_model.encode_image(images)
        img_feat1 /= img_feat1.norm(dim=-1, keepdim=True)
        img_feat2 /= img_feat2.norm(dim=-1, keepdim=True)

        logits = clip_model.get_final_distribution(
            text_feat1, text_feat2, img_feat1, img_feat2, texts)
        acc += cls_acc(logits, target) * images.size(0)
        tot += images.size(0)

    return acc / tot


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth_path", default="./results/only_loss-con_else/lora_ckpt_imagenet_2shots.pth", help="LoRA checkpoint 路径")
    parser.add_argument("--gpu",      type=int, default=0)
    parser.add_argument("--shots",    type=int, default=1, choices=[1, 2, 4, 8, 16])
    parser.add_argument("--data_root",default="/mnt/wang/DATA/", help="ImageNet 根目录")
    parser.add_argument("--domain_version",default="imagenetv2", help="跨域验证数据集", choices=["imagenetv2", "imagenet_r", "imagenet_a", "imagenet_sketch"])
    parser.add_argument("--batch_size",type=int,default=256)
    return parser.parse_args()


def load_lora_checkpoint(clip_model, pth_path):
    """仅把可训练 LoRA 参数加载进来，其余权重保持 CLIP 原始 frozen 状态"""
    ckpt = torch.load(pth_path, map_location="cpu")
    clip_model.load_state_dict(ckpt, strict=False)
    print(f"[LOAD] LoRA checkpoint from {pth_path}")


def main():
    args = get_args()
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_device(args.gpu)

    # ---- 1. 构建 CLIP 模型（frozen） ----
    clip_model, preprocess = clip.load("ViT-B/16", device="cpu")
    clip_model.eval()

    # ---- 2. 加载 LoRA 权重 ----
    load_lora_checkpoint(clip_model, args.pth_path)
    clip_model = clip_model.to(device)

    # ---- 3. 构建 ImageNet 数据 loader ----
    dataset = build_dataset(args.domain_version, args.data_root, args.shots, preprocess)
    test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=256, num_workers=8, shuffle=False, pin_memory=True)

    # ---- 4. 直接调用你已有的 evaluate 函数 ----
    acc = evaluate_lora(args, clip_model, test_loader, dataset)
    print(f"\n**** ImageNet {args.shots}-shot accuracy: {acc:.2f}% ****\n")


if __name__ == "__main__":
    main()