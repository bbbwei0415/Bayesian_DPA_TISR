import torch
import torch.nn as nn
import torch.nn.functional as F
from math import ceil


def Conv2d_stride2(kernel_size, dilation):
    padding = ceil(0.5 * (kernel_size * dilation - dilation - 2 + 1))
    return padding


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, inplace=True):
        super().__init__()
        padding = Conv2d_stride2(kernel_size, dilation)

        self.convBlock1 = nn.Sequential(
            nn.ReLU(inplace=inplace),
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=2,
                      padding=padding, dilation=dilation, bias=False),
            nn.ReLU(inplace=inplace),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same', bias=True),
        )

        self.convBlock2 = nn.Sequential(
            nn.ReLU(inplace=inplace),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same', bias=True),
            nn.ReLU(inplace=inplace),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same', bias=True),
        )

        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, padding=0, bias=True)

    def forward(self, x):
        x1 = self.convBlock1(x)
        x1 = x1 + self.skip(x)
        return x1 + self.convBlock2(x1)


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, inplace=True):
        super().__init__()
        self.convBlock1 = nn.Sequential(
            nn.ReLU(inplace=inplace),
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True),
            nn.ReLU(inplace=inplace),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same', bias=True),
        )

        self.convBlock2 = nn.Sequential(
            nn.ReLU(inplace=inplace),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same', bias=True),
            nn.ReLU(inplace=inplace),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same', bias=True),
        )

        self.skip = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True)

    def forward(self, x):
        x1 = self.convBlock1(x)
        x1 = x1 + self.skip(x)
        return x1 + self.convBlock2(x1)


class UNET(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=[32, 64, 128, 256],
                 stem_channels=32, inplace=True):
        super().__init__()
        self.unetEncoder = nn.ModuleList()
        self.unetDecoder = nn.ModuleList()

        feats = features
        stem = stem_channels

        self.ConvIn = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=stem, kernel_size=3, padding='same', bias=True),
            nn.ReLU(inplace=inplace),
        )

        self.unetEncoder.append(DownBlock(stem, feats[0], kernel_size=9, dilation=3, inplace=inplace))
        self.unetEncoder.append(DownBlock(feats[0], feats[1], kernel_size=3, dilation=1, inplace=inplace))
        self.unetEncoder.append(DownBlock(feats[1], feats[2], kernel_size=3, dilation=1, inplace=inplace))
        self.unetEncoder.append(DownBlock(feats[2], feats[3], kernel_size=3, dilation=1, inplace=inplace))

        rev_feats = features[::-1]
        self.unetDecoder.append(UpBlock(rev_feats[0], rev_feats[1], inplace=inplace))
        self.unetDecoder.append(UpBlock(rev_feats[1], rev_feats[2], inplace=inplace))
        self.unetDecoder.append(UpBlock(rev_feats[2], rev_feats[3], inplace=inplace))
        self.unetDecoder.append(UpBlock(rev_feats[3], stem, inplace=inplace))

        self.ConvOut = nn.Conv2d(in_channels=stem, out_channels=out_channels, kernel_size=3, padding='same', bias=True)

    def forward(self, x):
        skip_connects = []
        x = self.ConvIn(x)

        for downblock in self.unetEncoder:
            x = downblock(x)
            skip_connects.append(x)

        skip_connects.pop(-1)
        skip_connects = skip_connects[::-1]

        for ii in range(0, len(self.unetDecoder) - 1):
            x = self.unetDecoder[ii](x)
            x = torch.add(x, skip_connects[ii], alpha=0.5)

        x = self.unetDecoder[-1](x)
        return self.ConvOut(x)


class FlexibleReconstructionHead(nn.Module):
    """
    bayesian=True  -> 输出 (B,2,H,W): mu, sigma
    bayesian=False -> 输出 (B,1,H,W): pred
    """
    def __init__(self, mid_channels=64, scale=1, bayesian=True, sigma_act="softplus", sigma_eps=1e-4):
        super().__init__()
        self.scale = scale
        self.bayesian = bayesian
        self.sigma_act = sigma_act
        self.sigma_eps = sigma_eps

        self.trunk = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.pre_shuffle = nn.Conv2d(mid_channels, 64 * (scale ** 2), 3, 1, 1)
        self.ps = nn.PixelShuffle(scale)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)

        out_channels = 2 if bayesian else 1
        self.conv_out = nn.Conv2d(64, out_channels, 3, 1, 1)

    def _sigma(self, sigma_raw):
        if self.sigma_act == "sigmoid":
            return torch.sigmoid(sigma_raw) + self.sigma_eps
        return F.softplus(sigma_raw) + self.sigma_eps

    def forward(self, feat_lr, center_lr):
        x = self.trunk(feat_lr)
        x = F.leaky_relu(self.pre_shuffle(x), 0.1, inplace=True)
        x = self.ps(x)
        x = F.leaky_relu(self.conv_hr(x), 0.1, inplace=True)
        x = self.conv_out(x)

        center_up = F.interpolate(center_lr, scale_factor=self.scale, mode="bilinear", align_corners=False)

        if self.bayesian:
            mu = x[:, 0:1] + center_up
            sigma = self._sigma(x[:, 1:2])
            return torch.cat([mu, sigma], dim=1)

        pred = x + center_up
        return pred


class LR9BayesSR(nn.Module):
    """
    输入: lr9 (B,9,h,w)
    第4通道是 04_center
    bayesian=True  -> 输出 (B,2,h,w) when scale=1
    bayesian=False -> 输出 (B,1,h,w) when scale=1
    """
    def __init__(self, mid_channels=64, scale=1, unet_features=[32, 64, 128, 256],
                 stem_channels=32, bayesian=True):
        super().__init__()
        self.bayesian = bayesian

        self.fusion = UNET(
            in_channels=9,
            out_channels=mid_channels,
            features=unet_features,
            stem_channels=stem_channels,
            inplace=False
        )
        self.head = FlexibleReconstructionHead(
            mid_channels=mid_channels,
            scale=scale,
            bayesian=bayesian,
            sigma_act="softplus",
            sigma_eps=1e-4
        )

    def forward(self, lr9):
        center = lr9[:, 4:5]
        feat = self.fusion(lr9)
        out = self.head(feat, center)
        return out