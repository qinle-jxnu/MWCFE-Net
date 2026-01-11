import torch
from torch import nn
import torch.nn.functional as F
import pytorch_wavelets as wavelets
from model.wtconv2d import WTConv2d

class wtlayer(nn.Module):
    def __init__(self, inchannel, outchannel):
        super(wtlayer, self).__init__()
        self.wtconv = WTConv2d(inchannel,outchannel)
        self.downconv = nn.Conv2d(inchannel,inchannel,kernel_size=3,padding=1,stride=2)

    def forward(self, x):
        out = self.wtconv(x)
        out = self.downconv(out)

        return out

class MWCAR(nn.Module):
    def __init__(self, sensing_rate):
        super(MWCAR, self).__init__()
        self.sensing_rate = sensing_rate
        self.base = 32
        self.blocksize = 32
        n_feats_dmcs = 64

        if sensing_rate == 0.5:
            # 0.5000
            self.mswt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 2, kernel_size=1, padding=0, stride=1, bias=False),
            )
            self.m1 = 2
            self.m2 = 2
            self.amplify = 0

        elif sensing_rate == 0.25:
            # 0.2500
            self.mswt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 4, kernel_size=1, padding=0, stride=1, bias=False)
            )
            self.m1 = 4
            self.m2 = 4
            self.amplify = 4

        elif sensing_rate == 0.125:
            # 0.1250
            self.mswt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 2, kernel_size=1, padding=0, stride=1, bias=False)
            )
            self.m1 = 2
            self.m2 = 4
            self.amplify = 4

        elif sensing_rate == 0.0625:
            # 0.0625
            self.mswt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 4, kernel_size=1, padding=0, stride=1, bias=False),
            )
            self.m1 = 4
            self.m2 = 8
            self.amplify = 8

        elif sensing_rate == 0.03125:
            # 0.03125

            self.mswt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 2, kernel_size=1, padding=0, stride=1, bias=False),
            )
            self.m1 = 2
            self.m2 = 8
            self.amplify = 8
        self.initial = nn.Sequential(
            nn.Conv2d(self.m1, self.m2 ** 2, kernel_size=1, padding=0, stride=1, bias=False),
        )
        self.base = int(self.base + self.amplify)

        self.conv1 = nn.Conv2d(1, self.base, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv3 = nn.Conv2d(1, self.base, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv2 = nn.Conv2d(self.base, 1, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv4 = nn.Conv2d(2*self.base,self.base,kernel_size=1)
        self.num_layers = 9

        modules_tmp = [
            ARM(dim=self.base, m1=self.m1, m2=self.m2, mswt=self.mswt, init=self.initial, layers=_) for _ in
            range(self.num_layers)
        ]

        self.ARM = nn.ModuleList(modules_tmp)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.mswt(x)
        x = self.initial(y)
        initial = nn.PixelShuffle(self.m2)(x)
        out = self.relu(self.conv1(initial))
        pre = self.relu(self.conv3(initial))

        for i in range(self.num_layers):
            out = self.ARM[i](out, pre ,y)
            pre = torch.cat((pre, out), dim=1)
            pre = self.conv4(pre)

        out = self.conv2(out)
        return out + initial, initial

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out) * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class cbam_block(nn.Module):
    def __init__(self, channel, ratio=8, kernel_size=7):
        super(cbam_block, self).__init__()
        self.channelattention = ChannelAttention(channel, ratio=ratio)
        self.spatialattention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = self.channelattention(x)
        x = x * self.spatialattention(x)
        return x


class CLCAM(nn.Module):
    def __init__(self, dim):
        super(CLCAM, self).__init__()
        self.dim = dim
        self.conv_q = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, stride=1, groups=dim)
        )
        self.conv_kv = nn.Sequential(
            nn.Conv2d(dim, 2*dim, kernel_size=1),
            nn.Conv2d(2*dim,2*dim,kernel_size=3, padding=1, stride=1, groups=dim)
        )
        self.norm1 = nn.BatchNorm2d(dim)
        self.norm2 = nn.BatchNorm2d(dim)
        self.scale = dim ** -0.5
        self.softmax = nn.Softmax(dim=1)
        self.dwconv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3,padding=1,groups=dim),
            nn.Conv2d(dim, dim, kernel_size=1)
        )
    def forward(self, x, y):
        b, c, h, w = x.size()
        x = self.norm1(x)
        y = self.norm2(y)
        q = self.conv_q(x).view(b, c, -1)
        k,v = self.conv_kv(y).chunk(2,dim = 1)
        k = k.view(b, c, -1)
        v = v.view(b, c, -1)
        att =torch.matmul(q, k.transpose(1, 2))
        att = self.softmax(att * self.scale)
        out = torch.matmul(att,v).view(b, c, h, w)
        out = self.dwconv(out)
        return out


class ResBlock(nn.Module):
    def __init__(self, dim):
        super(ResBlock, self).__init__()

        self.res = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )

    def forward(self, x):
        return x + self.res(x)
class DSAFM(nn.Module):
    def __init__(self,dim):
        super(DSAFM, self).__init__()
        self.dim = dim
        self.conv1 = nn.Sequential(
            nn.Conv2d(2*self.dim, self.dim, kernel_size=1),
            nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1,groups=self.dim)
        )
        self.GAP = nn.AdaptiveAvgPool2d(1)
        self.CGC = nn.Sequential(
            nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1)
        )
        self.conv2 = nn.Conv2d(self.dim,self.dim,kernel_size=1)
        self.CGC2 = nn.Sequential(
            nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1)
        )
        self.sigmoid = nn.Sigmoid()
        self.conv3=nn.Conv2d(2*self.dim,1,kernel_size=1)
    def forward(self, x,y):
        x_y = torch.cat([x,y], dim=1)
        x_1 = self.conv1(x_y)
        x_2 = self.GAP(x_1)
        x_2 = self.CGC(x_2)
        x_2 = self.conv2(x_2)
        x_2 = self.sigmoid(x_2)
        x_3 = self.CGC2(x_1)
        x_3 = self.sigmoid(x_3)
        x_out = x*x_2
        y_out = y*x_3
        out = torch.cat([x_out, y_out], dim=1)
        out = self.conv3(out+x_y)
        return out

class ARM(nn.Module):
    def __init__(self, dim=32, m1=2, m2=2, mswt=None, init=None, layers=None):
        super(ARM, self).__init__()
        self.mswt = mswt
        self.init = init
        self.dim = dim
        self.m1 = m1
        self.m2 = m2
        self.x_conv1 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=2, padding=0, stride=2, bias=True),
            nn.ReLU(),
        )
        self.x_conv2 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=2, padding=0, stride=2, bias=True),
            nn.ReLU(),
        )
        self.x_conv3 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, padding=0, stride=2, bias=True),
            nn.ReLU(),
        )

        self.mix0 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=1, bias=True),
            nn.ReLU(),
        )
        self.mix1 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            # 1/2
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=2, bias=True),
            nn.ReLU(),
        )

        self.mix2 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            # 1/4大小
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=4, bias=True),
            nn.ReLU(),
        )
        self.mix3 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            # 1/8大小
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=8, bias=True),
            nn.ReLU(),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True, groups=2),
            nn.ReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, kernel_size=3, padding=1, bias=True, groups=4),
            nn.ReLU(),
            nn.PixelShuffle(2)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True, groups=2),
            nn.ReLU(),
        )
        self.conv6 = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, kernel_size=3, padding=1, bias=True, groups=4),
            nn.ReLU(),
            nn.PixelShuffle(2)
        )
        self.conv7 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )
        self.conv8 = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, kernel_size=3, padding=1, bias=True, groups=4),
            nn.ReLU(),
            nn.PixelShuffle(2)
        )
        self.conv9 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )
        self.conv10 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU()
        )

        self.cat_conv = nn.Sequential(
            nn.Conv2d(2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
            nn.Conv2d(dim, 1, kernel_size=3, padding=1, bias=True),
            nn.ReLU()
        )

        self.conv1 = nn.Conv2d(1, self.dim, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv2 = nn.Conv2d(self.dim, 1, kernel_size=3, padding=1, stride=1, bias=True)

        self.o11 = nn.Parameter(torch.tensor(0.3), requires_grad=True)
        self.o21 = nn.Parameter(torch.tensor(0.7), requires_grad=True)
        self.o12 = nn.Parameter(torch.tensor(0.3), requires_grad=True)
        self.o22 = nn.Parameter(torch.tensor(0.7), requires_grad=True)
        self.o13 = nn.Parameter(torch.tensor(0.3), requires_grad=True)
        self.o23 = nn.Parameter(torch.tensor(0.7), requires_grad=True)

        self.ca1 = cbam_block(dim)
        self.ca2 = cbam_block(dim)
        self.res = ResBlock(dim)
        self.att = CLCAM(dim) if (layers + 1) % 4 == 0 else None
        self.base = DSAFM(self.dim)

    def forward(self, x, pre, y=None):
        y0 = self.mix0(y)
        y1 = self.mix1(y)  # 1/2
        y2 = self.mix2(y)  # 1/4
        y3 = self.mix3(y)  # 1/8

        f1 = self.x_conv1(x)
        f2 = self.x_conv2(f1)
        f3 = self.x_conv3(f2)

        f7 = self.conv3(torch.cat([f3, y3], dim=1))  # 1/8
        f8 = self.conv4(torch.cat([f7, f3], dim=1))  # 1/4

        f9 = self.conv5(torch.cat([f8, y2], dim=1))  # 1/4
        f10 = self.conv6(torch.cat([f9, f2], dim=1))  # 1/2

        f11 = self.conv7(torch.cat([f10, y1], dim=1))  # 1/2
        f12 = self.conv8(torch.cat([f11, f1], dim=1))  # 1/1

        tmp12 = self.base(f12,x)

        delta = self.mswt(tmp12) - y
        init_delta = self.conv1(nn.PixelShuffle(self.m2)(self.init(delta)))
        f12 = f12 + self.res(init_delta)

        f12 = f12 + self.att(f12,pre) if self.att is not None else f12
        f13 = self.conv9(torch.cat([f12, y0], dim=1))  # 1/1
        f14 = self.conv10(torch.cat([f13, x], dim=1))  # 1/1

        return f14
