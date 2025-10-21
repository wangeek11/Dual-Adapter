import torch
import numpy as np

ALIGN_LAYER = {
    'all': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    'top': [6, 7, 8, 9, 10, 11],
    'bottom': [0, 1, 2, 3, 4, 5],
    'top_1': [7, 8, 9, 10, 11],
    'top_2': [8, 9, 10, 11],
    'top_3': [9, 10, 11],
    'top_4': [10, 11],
    'last': [11],
    'self': [0, 11],
}

def get_hook(name, modality, outputs):
    def hook(module, input, output):
        # outputs[modality][name] = output[:, 0, :]
        outputs[modality][name] = output
    return hook

def get_resblocks_hook_1(name, modality, outputs):
    def hook(module, input, output):
        # outputs[modality][name] = output[:, 0, :]
        outputs[modality][name] = output[0]
    return hook

def get_resblocks_hook_2(name, modality, outputs):
    def hook(module, input, output):
        # outputs[modality][name] = output[:, 0, :]
        outputs[modality][name] = output[1]
    return hook

# def get_hook(name, type, outputs_list):
#     def hook(module, input, output):
#         outputs_list.append(output[:, 0, :])  # 将输出添加到对应的列表中
#     return hook

def coral(outputs, args):
    '''
    outputs={
        'visual': {(output of each layer)},
        'text': {(output of each layer)}
    }
    '''
    # visual_layers = len(outputs['visual'])
    # text_layers = len(outputs['text'])

    # assert visual_layers == text_layers

    visual_layers = len(ALIGN_LAYER[args.layer])
    vals = 0
    for layer in ALIGN_LAYER[args.layer]:

        # vals = vals + \
        #     torch.nn.functional.l1_loss(outputs['text'][f'text_layer_{layer}'].mean(dim=-1).var(unbiased=True), outputs['visual'][f'visual_layer_{layer}'].mean(dim=-1).var(unbiased=True))

        # vals = vals + \
            # torch.nn.functional.l1_loss(outputs['text'][f'text_layer_{layer}'].var(unbiased=True), outputs['visual'][f'visual_layer_{layer}'].var(unbiased=True))

        vals = vals + val(outputs['text'][f'text_layer_{layer}'], outputs['visual'][f'visual_layer_{layer}'])

    return vals / visual_layers

def resize_matrix_linear_interpolation(matrix, new_size):
    """
    使用线性插值将矩阵调整到指定的新尺寸。

    参数:
    matrix (numpy.ndarray): 原始矩阵。
    new_size (int): 目标矩阵的维度（假设目标矩阵是正方形的）。

    返回:
    numpy.ndarray: 调整大小后的新矩阵。
    """
    old_size = matrix.shape[0]  # 假设原始矩阵是正方形的
    if old_size == new_size:
        return matrix  # 如果大小相同，直接返回原始矩阵

    # 创建一个新的目标尺寸矩阵
    new_matrix = np.zeros((new_size, new_size))

    # 插值比例
    scale = (old_size - 1) / (new_size - 1)

    # 对每个新矩阵的元素进行线性插值
    for i in range(new_size):
        for j in range(new_size):
            # 计算在原矩阵中的位置
            x = i * scale
            y = j * scale

            # 找到最近的两个整数坐标
            x1, y1 = int(np.floor(x)), int(np.floor(y))
            x2, y2 = min(x1 + 1, old_size - 1), min(y1 + 1, old_size - 1)

            # 计算插值权重
            alpha = x - x1
            beta = y - y1

            # 线性插值
            new_matrix[i, j] = (1 - alpha) * (1 - beta) * matrix[x1, y1] + \
                               alpha * (1 - beta) * matrix[x2, y1] + \
                               (1 - alpha) * beta * matrix[x1, y2] + \
                               alpha * beta * matrix[x2, y2]

    return new_matrix


def val(text, img):
    # text: [bs, dim]
    # img: [bs, dim]


    dim = text.shape[-1]

    # assert text.shape[0] == img.shape[0]
    bst = text.shape[0]
    bsi = img.shape[0]
    # text conv 77*77
    ct = ((text - text.mean(dim=0)) @ (text - text.mean(dim=0)).t()) / (bst-1)
    # img conv  192*192
    # nii_row = torch.ones((1, bsi), dtype=text.dtype).to(text.device)
    ci = ((img - img.mean(dim=0)) @ (img - img.mean(dim=0)).t()) / (bsi-1)

    ct_new = resize_matrix_linear_interpolation(ct, 197)
    ct_new = torch.tensor(ct_new, dtype=torch.float32)
    ct_new = ct_new.cuda()

    # 维度不匹配，image197x197, text 77x77
    coral = (ci - ct_new).pow(2).sum()

    return coral

def make_linear_trainable(model):
    for n, p in model.named_parameters():
        if 'align' in n:
            p.requires_grad = True