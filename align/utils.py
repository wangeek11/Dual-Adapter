import torch


def get_hook(name, modality, outputs):
    def hook(module, input, output):
        outputs[modality][name] = output
    return hook

def coral(outputs):
    '''
    outputs={
        'visual': {(output of each layer)},
        'text': {(output of each layer)}
    }
    '''
    visual_layers = len(outputs['visual'])
    text_layers = len(outputs['text'])

    assert visual_layers == text_layers



def coral(text, img):
    # text: [bs, dim]
    # img: [bs, dim]
    dim = text.shape[-1]

    # assert text.shape[0] == img.shape[0]
    bst = text.shape[0]
    bsi = img.shape[0]
    # 1 matix
    nit_row = torch.ones((1, bst), dtype=text.dtype).to(text.device)
    # text conv
    ct = ((text.t() @ text).diag() - (nit_row @ text).pow(2) / bst) / (bst-1)
    # img conv
    nii_row = torch.ones((1, bsi), dtype=text.dtype).to(text.device)
    ci = ((img.t() @ img).diag() - (nii_row @ img).pow(2) / bsi) / (bsi-1)

    coral = (ci - ct).pow(2).sum()

    return coral