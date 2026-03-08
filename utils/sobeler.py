import torch
import numpy as np
from torch import nn


def get_sobel(in_chan, out_chan):
    # print("use sobel")
    filter_x = np.array([[1, 0, -1],
                         [2, 0, -2],
                         [1, 0, -1]]).astype(np.float32)

    filter_y = np.array([[1, 2, 1],
                         [0, 0, 0],
                         [-1, -2, -1]]).astype(np.float32)

    filter_x = filter_x.reshape((1, 1, 3, 3))
    filter_x = np.repeat(filter_x, in_chan, axis=1)
    filter_x = np.repeat(filter_x, out_chan, axis=0)

    filter_y = filter_y.reshape((1, 1, 3, 3))
    filter_y = np.repeat(filter_y, in_chan, axis=1)
    filter_y = np.repeat(filter_y, out_chan, axis=0)

    filter_x = torch.from_numpy(filter_x).cuda()  # 将 filter_x 移动到 GPU 上
    filter_y = torch.from_numpy(filter_y).cuda()  # 将 filter_y 移动到 GPU 上

    filter_x = nn.Parameter(filter_x, requires_grad=False)
    filter_y = nn.Parameter(filter_y, requires_grad=False)

    conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_x.weight = filter_x

    conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_y.weight = filter_y

    sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
    sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))

    return sobel_x, sobel_y


def run_sobel(conv_x, conv_y, input):
    input = input.cuda()  # 将输入数据移动到 GPU 上
    conv_x = conv_x.cuda()  # 将 conv_x 层移动到 GPU 上
    conv_y = conv_y.cuda()  # 将 conv_y 层移动到 GPU 上
    g_x = conv_x(input)
    g_y = conv_y(input)
    g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2))
    return torch.sigmoid(g) * input


# # 示例使用
# input_data = torch.randn(1, 3, 256, 256)  # 输入数据，假设为一张 256x256 的 RGB 图像
# sobel_x, sobel_y = get_sobel(in_chan=3, out_chan=64)  # 获取 Sobel 运算所需的卷积层
#
# # 运行 Sobel 滤波
# result = run_sobel(sobel_x, sobel_y, input_data)
# print(result)
