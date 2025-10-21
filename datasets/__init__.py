from .oxford_pets import OxfordPets
from .eurosat import EuroSAT
from .ucf101 import UCF101
from .sun397 import SUN397
from .caltech101 import Caltech101
from .dtd import DescribableTextures
from .fgvc import FGVCAircraft
from .food101 import Food101
from .oxford_flowers import OxfordFlowers
from .stanford_cars import StanfordCars
from .imagenet import ImageNet


dataset_list = {
                "oxford_pets": OxfordPets,
                "eurosat": EuroSAT,
                "ucf101": UCF101,
                "sun397": SUN397,
                "caltech101": Caltech101,
                "DTD": DescribableTextures,
                "fgvc": FGVCAircraft,
                "food101": Food101,
                "oxford_flowers": OxfordFlowers,
                "stanford_cars": StanfordCars,
                "imagenet": ImageNet,
                "imagenetv2": ImageNet,
                "imagenet_r": ImageNet,
                "imagenet_a": ImageNet,
                "imagenet_sketch": ImageNet
                }


def build_dataset(dataset, root_path, shots, preprocess, domain_version=None):
    if dataset == 'imagenet':
        return dataset_list[dataset](root_path, shots, preprocess)
    elif dataset == 'imagenetv2':
        return dataset_list['imagenet'](root_path, shots, preprocess, domain_version='imagenetv2')
    elif dataset == 'imagenet_r':
        return dataset_list['imagenet'](root_path, shots, preprocess, domain_version='imagenet_r')
    elif dataset == 'imagenet_a':
        return dataset_list['imagenet'](root_path, shots, preprocess, domain_version='imagenet_a')  
    elif dataset == 'imagenet_sketch':
        return dataset_list['imagenet'](root_path, shots, preprocess, domain_version='imagenet_sketch')
    else:
        return dataset_list[dataset](root_path, shots)