from collections import OrderedDict
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import copy


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class ModifiedCLIP(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.encode_image = clip_model.encode_image
        self.encode_text = clip_model.encode_text

        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.visual = clip_model.visual
        self.transformer = clip_model.transformer


        self.vocab_size = clip_model.vocab_size
        self.ln_final = clip_model.ln_final

        self.text_projection = clip_model.text_projection
        self.logit_scale = clip_model.logit_scale

        single_linear = nn.Linear(self.visual.transformer.width, self.transformer.width, dtype=self.text_projection.dtype, device=self.text_projection.device)        # img to text
        # self.align_linear = _get_clones(single_linear, self.visual.transformer.layers)
        self.align_linear = _get_clones(single_linear, self.visual.transformer.layers)

    def img2text(self, output):
        """
            output:['visual']['visual_layer_{i}']
                   ['text']['text_layer_{i}']
        """
        for i in range(self.visual.transformer.layers):
            output['visual'][f'visual_layer_{i}'] = self.align_linear[i](output['visual'][f'visual_layer_{i}'])
        return output
    
    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # normalized features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_image, logits_per_text

