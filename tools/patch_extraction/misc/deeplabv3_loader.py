#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from torchvision.models.segmentation import DeepLabV3
from torchvision.models.segmentation.deeplabv3 import DeepLabHead   # changes from torchvision.models.segmentation.segmentation
from torchvision.models.segmentation.deeplabv3 import FCNHead
from torchvision.models.segmentation.deeplabv3 import IntermediateLayerGetter
from torchvision.models import resnet18
import torch
import torch.nn as nn


class DeepLabV3resnet18(nn.Module):
    def __init__(self, num_classes, aux = False):
        super().__init__()
        backbone = resnet18(num_classes = num_classes)
        return_layers = {"layer4": "out"}
        backbone = IntermediateLayerGetter(backbone, return_layers=return_layers)
        aux_classifier = FCNHead(256, num_classes) if aux else None
        classifier = DeepLabHead(512,num_classes)
        self.full_model =  DeepLabV3(backbone, classifier = classifier)

    def forward(self,x):
        return self.full_model(x)['out']


def load_model(conf, aux=False):
     num_classes = conf['n_classes']
     return DeepLabV3resnet18(num_classes), torch.device(0 if torch.cuda.is_available() else "cpu"), 'deeplabv3'




