"""Models. Every model maps (B,C,H,W) inputs to (B,1,H,W) logits.

GPDL is adapted from the CircuitNet reference implementation
(github.com/circuitnet/CircuitNet, routability_ir_drop_prediction/models/gpdl.py,
BSD 3-Clause, (c) 2022-2025 School of Integrated Circuits, Peking University).
The only change is that its final Sigmoid moves into the loss and metrics, so
all models share the logit interface.

Pretrained encoders (ResNet-34, MiT-B2) come from segmentation_models_pytorch with ImageNet weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- GPDL (CircuitNet FCN)
class _conv(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, 1),
            nn.InstanceNorm2d(dim_out, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim_out, dim_out, 3, 1, 1),
            nn.InstanceNorm2d(dim_out, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.main(x)


class _upconv(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(dim_in, dim_out, 4, 2, 1),
            nn.InstanceNorm2d(dim_out, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.main(x)


class GPDL(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Encoder
        self.c1 = _conv(in_channels, 32)
        self.c2 = _conv(32, 64)
        self.c3 = nn.Sequential(nn.Conv2d(64, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.Tanh())
        # Decoder
        self.d1 = _conv(32, 32)
        self.u1 = _upconv(32, 16)
        self.d2 = _conv(16, 16)
        self.u2 = _upconv(32 + 16, 4)
        self.head = nn.Conv2d(4, out_channels, 3, 1, 1)
        for m in self.modules():  # CircuitNet's generation_init_weights
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        h1 = self.c1(x)
        skip = F.max_pool2d(h1, 2)
        h = self.c3(F.max_pool2d(self.c2(skip), 2))
        d = self.d2(self.u1(self.d1(h)))
        return self.head(self.u2(torch.cat([d, skip], dim=1)))


# ---------------------------------------------------------------- U-Net
class _double_conv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Ronneberger et al. (2015) with padded convs and BatchNorm; base=32, depth=4 -> 7.8M params.

    depth sets the number of 2x downsamplings, so the receptive field; dropout is applied at the bottleneck.
    """

    def __init__(self, in_channels=3, base=32, depth=4, dropout=0.0):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_double_conv(in_channels, ch[0])] +
                                 [_double_conv(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([_double_conv(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        skips = []
        x = self.enc[0](x)
        for enc in self.enc[1:]:
            skips.append(x)
            x = enc(F.max_pool2d(x, 2))
        x = self.drop(x)
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


# ---------------------------------------------------------------- Logistic regression
class LogReg(nn.Module):
    """Per-tile logistic regression, p_i = sigmoid(w^T x_i + b), written as a 1x1 conv."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.linear = nn.Conv2d(in_channels, 1, 1)

    def forward(self, x):
        return self.linear(x)


class LogRegContext(nn.Module):
    """Logistic regression on fixed neighbourhood features: each channel box-averaged at several scales."""

    def __init__(self, in_channels=3, scales=(1, 3, 9, 33)):
        super().__init__()
        self.scales = scales
        self.linear = nn.Conv2d(in_channels * len(scales), 1, 1)

    def forward(self, x):
        feats = [x if k == 1 else F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)
                 for k in self.scales]
        return self.linear(torch.cat(feats, dim=1))


class Heuristic(nn.Module):
    """No learning: the score is the sum of the raw input maps (e.g. RUDY, or eGR H+V overflow)."""

    def forward(self, x):
        return x.sum(dim=1, keepdim=True)


# ---------------------------------------------------------------- Pretrained encoders (segmentation_models_pytorch)
SMP = {
    'unet_r34': ('Unet', 'resnet34'),
    'deeplab_r34': ('DeepLabV3Plus', 'resnet34'),
    'segformer_b2': ('Segformer', 'mit_b2'),
}


class _Adapter(nn.Module):
    """Learned 1x1 projection to 3 channels, for encoders that only accept RGB-shaped input."""

    def __init__(self, in_channels, net):
        super().__init__()
        self.proj, self.net = nn.Conv2d(in_channels, 3, 1), net

    def forward(self, x):
        return self.net(self.proj(x))


def _smp(name, in_channels, pretrained):
    import segmentation_models_pytorch as smp
    arch, encoder = SMP[name]
    weights = 'imagenet' if pretrained else None
    try:
        return getattr(smp, arch)(encoder_name=encoder, encoder_weights=weights, in_channels=in_channels, classes=1)
    except (ValueError, NotImplementedError):
        net = getattr(smp, arch)(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=1)
        return _Adapter(in_channels, net)


MODELS = ['gpdl', 'unet', 'logreg', 'logreg_ctx', 'heuristic'] + list(SMP)


def build_model(name, in_channels=3, base=32, depth=4, dropout=0.0, pretrained=False):
    if name == 'gpdl':
        return GPDL(in_channels)
    if name == 'unet':
        return UNet(in_channels, base=base, depth=depth, dropout=dropout)
    if name == 'logreg':
        return LogReg(in_channels)
    if name == 'logreg_ctx':
        return LogRegContext(in_channels)
    if name == 'heuristic':
        return Heuristic()
    if name in SMP:
        return _smp(name, in_channels, pretrained)
    raise ValueError(name)


def build_from_args(a):
    """Model for a run's saved args; runs from before these options existed get their defaults."""
    return build_model(a['model'], in_channels=len(a.get('channel_list', [0, 1, 2])), base=a.get('base', 32),
                       depth=a.get('depth', 4), dropout=a.get('dropout', 0.0), pretrained=False)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
