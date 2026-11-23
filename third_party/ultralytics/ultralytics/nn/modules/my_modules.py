import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from .conv import Conv
__all__ = (
    "Conv")

class SeparableConv2d(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, relu_first=True,
                 bias=False, norm_layer=nn.BatchNorm2d):
        super().__init__()
        depthwise = nn.Conv2d(inplanes, inplanes, kernel_size,
                              stride=stride, padding=dilation,
                              dilation=dilation, groups=inplanes, bias=bias)
        bn_depth = norm_layer(inplanes)
        pointwise = nn.Conv2d(inplanes, planes, 1, bias=bias)
        bn_point = norm_layer(planes)

        if relu_first:
            self.block = nn.Sequential(OrderedDict([('relu', nn.ReLU()),
                                                    ('depthwise', depthwise),
                                                    ('bn_depth', bn_depth),
                                                    ('pointwise', pointwise),
                                                    ('bn_point', bn_point)
                                                    ]))
        else:
            self.block = nn.Sequential(OrderedDict([('depthwise', depthwise),
                                                    ('bn_depth', bn_depth),
                                                    ('relu1', nn.ReLU(inplace=True)),
                                                    ('pointwise', pointwise),
                                                    ('bn_point', bn_point),
                                                    ('relu2', nn.ReLU(inplace=True))
                                                    ]))

    def forward(self, x):
        return self.block(x)

class FusHead(nn.Module):
    def __init__(self, norm_layer=nn.BatchNorm2d, inplane=256):
        super(FusHead, self).__init__()
        self.conv1 = SeparableConv2d(inplane*2, inplane, 3, norm_layer=norm_layer, relu_first=False)
        self.fc1 = nn.Conv2d(inplane, inplane // 16, kernel_size=1)
        self.fc2 = nn.Conv2d(inplane // 16, inplane, kernel_size=1)

    def forward(self, c, att_map):
        if c.size() != att_map.size():
            att_map  = F.interpolate(att_map, c.size()[2:], mode='bilinear', align_corners=True)

        atted_c = c * att_map
        x = torch.cat([c, atted_c], 1)#512
        x = self.conv1(x) #256

        weight = F.avg_pool2d(x, x.size(2))
        weight = F.relu(self.fc1(weight))
        weight = torch.sigmoid(self.fc2(weight))
        x = x * weight
        return x

class Flow(nn.Module):
     def __init__(self, nclass: int = 80, ch: tuple = (), input_size=(640, 640), norm_layer=nn.BatchNorm2d):
        super(Flow, self).__init__()
        # self.use_aspp = cfg.MODEL.DEEPLABV3_PLUS.USE_ASPP
        # self.use_decoder = cfg.MODEL.DEEPLABV3_PLUS.ENABLE_DECODER
        c1_channels, c2_channel, c3_channel = ch
        self.input_size = input_size
    
        self.c1_block = Conv(c1_channels, 48, act=nn.ReLU)
        self.c2_block =Conv(c2_channel, 24, 1, act=nn.ReLU)

        self.block_c2 = nn.Sequential(
            SeparableConv2d(c3_channel+24, c3_channel+24, 3, norm_layer=norm_layer, relu_first=False),
            SeparableConv2d(c3_channel+24, c3_channel+24, 3, norm_layer=norm_layer, relu_first=False))

        self.block = nn.Sequential(
            SeparableConv2d(c3_channel+24+48, 256, 3, norm_layer=norm_layer, relu_first=False),
            SeparableConv2d(256, 256, 3, norm_layer=norm_layer, relu_first=False),
            nn.Conv2d(256, nclass, 1))


     def forward(self, x):
        c1, c2, c3 = x
        c1_size = c1.size()[2:]
        c2_size = c2.size()[2:]

        c3 = F.interpolate(c3, c2_size, mode='bilinear', align_corners=True)
        c2 = self.c2_block(c2)
        c2 = torch.cat([c3, c2], dim=1)
        c2 = self.block_c2(c2)

        c2 = F.interpolate(c2, c1_size, mode='bilinear', align_corners=True)
        c1 = self.c1_block(c1)
        c1 = torch.cat([c2, c1], dim=1)
        c1= self.block(c1)
        return  F.interpolate(c1, size=self.input_size, mode='bilinear', align_corners=True)
