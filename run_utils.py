
import random
import argparse  
import numpy as np 
import torch

from lora import run_lora

    

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def get_arguments():

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--gpu', default=2, type=int, help='0')
    # Dataset arguments
    parser.add_argument('--root_path', type=str, default='/mnt/wang/DATA')
    parser.add_argument('--dataset', type=str, default='oxford_flowers', choices=['imagenet', 'food101', 'ucf101', 'sun397', 'oxford_flowers'], help='dataset name')
    parser.add_argument('--shots', default=16, type=int)
    # Model arguments
    parser.add_argument('--backbone', default='ViT-B/16', type=str)
    # Training arguments
    parser.add_argument('--lr', default=3e-3, type=float)
    parser.add_argument('--n_iters', default=10, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    # LoRA arguments
    parser.add_argument('--position', type=str, default='all', choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'], help='where to put the LoRA modules')
    parser.add_argument('--encoder', type=str, choices=['text', 'vision', 'both'], default='both')
    parser.add_argument('--params', metavar='N', type=str, nargs='+', default=['q', 'k', 'v'], help='list of attention matrices where putting a LoRA') 
    parser.add_argument('--r', default=2, type=int, help='the rank of the low-rank matrices')
    parser.add_argument('--alpha', default=1, type=int, help='scaling (see LoRA paper)')
    parser.add_argument('--dropout_rate', default=0.25, type=float, help='dropout rate applied before the LoRA module')

    # align
    parser.add_argument('--layer', type=str, default='all')
    parser.add_argument('--beta', default=0.01, type=float, help='hyparameter of coral loss')

    # adam 
    parser.add_argument('--b1', default=0.9, type=float, help='hyparameter 1 of adam')
    parser.add_argument('--b2', default=0.999, type=float, help='hyparameter 1 of adam')
    
    parser.add_argument('--save_path', default=None, help='path to save the lora modules after training, not saved if None')
    parser.add_argument('--filename', default='lora_weights', help='file name to save the lora weights (.pt extension will be added)')
    
    parser.add_argument('--eval_only', default=False, action='store_true', help='only evaluate the LoRA modules (save_path should not be None)')

    parser.add_argument("--result_output_dir", type=str, default="./results/cka(onliy-weights)-loss_out(KL)/model", help="各种结果的保存目录")

    args = parser.parse_args()

    return args
    

        
