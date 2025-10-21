import torch
import torchvision.transforms as transforms
import clip
from datasets import build_dataset
from datasets.utils import build_data_loader

from utils import *
from run_utils import *
from lora import run_lora
import time
import os

import torch, os, time
from gpu_logger import GPU_MemoryLogger   # 新增import torch
torch.cuda.init()          # 强制把 CUDA context 建起来


# 设置环境变量以避免内存碎片化
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def main(args):
    
    # 1. 创建 logger，文件名里带数据集和 shots，避免覆盖
    log_csv = f"{args.result_output_dir}/gpu_mem/gpu_mem_{args.dataset}_{args.shots}shots.csv"
    logger = GPU_MemoryLogger(csv_path=log_csv, device_id=torch.cuda.current_device())

    # 2. 开始记录
    logger.start()
    
    try:
        set_random_seed(args.seed)
        
        # CLIP
        clip_model, preprocess = clip.load(args.backbone)

        clip_model.eval()
        logit_scale = 100

        # Prepare dataset
        print("Preparing dataset.")
            
        dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
        
        if args.dataset == 'imagenet':
            val_loader = torch.utils.data.DataLoader(dataset.val, batch_size=256, num_workers=8, shuffle=False, pin_memory=True)
            test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=256, num_workers=8, shuffle=False, pin_memory=True)
        else:
            val_loader = build_data_loader(data_source=dataset.val, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=8)
            test_loader = build_data_loader(data_source=dataset.test, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=8)
            
        train_loader = None
        if not args.eval_only:
            train_tranform = transforms.Compose([
                transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
            ])
            
            if args.dataset == 'imagenet':
                train_loader = torch.utils.data.DataLoader(dataset.train_x, batch_size=args.batch_size, num_workers=8, shuffle=True, pin_memory=True)
            else:
                train_loader = build_data_loader(data_source=dataset.train_x, batch_size=args.batch_size, tfm=train_tranform, is_train=True, shuffle=True, num_workers=8)

        run_lora(args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader)
    finally:
        # 3. 保证异常 / Ctrl-C 也能写盘
        logger.stop()

if __name__ == '__main__':
    args = get_arguments()
    

    datasets_to_test = ['fgvc',  "caltech101", "eurosat", 
                        "stanford_cars", "oxford_pets", "ucf101", 
                        "DTD", "food101", "oxford_flowers", 'imagenet'] # , "sun397"]  ## 'fgvc',  
    datasets_to_test = ['imagenet']

    # List of shots to test
    shots_to_test = [1, 2, 4, 8, 16]
    # shots_to_test = [16]

    weight_factor_test = [0.3, 0.5 , 0.7, 0.9]

    seed_to_test = [0, 1, 2]
    for dataset in datasets_to_test:
        for shots in shots_to_test:
            # for weight_factor in weight_factor_test:
            args.weight_factor = 0.1
            
            args.dataset = dataset
            args.shots = shots
            args.lr = 0.001
            args.seed = 0

            args.weight_decay = 0.001
            
            start_time = time.time()           
            main(args)
            end_time = time.time()
            elapsed_time = end_time - start_time
            with open(f"{args.result_output_dir}time_log.txt", "a") as log_file:
                log_file.write(f"Dataset: {dataset}, Shots: {shots}, Start Time: {start_time}, Elapsed Time: {elapsed_time:.2f} seconds\n")
