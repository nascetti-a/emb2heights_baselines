import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UpsampleBlock(nn.Module):
    """
    Bilinear Upsampling + Convolution.
    Smoother than PixelShuffle/TransposeConv, avoids checkerboard artifacts.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class LightUNet(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(LightUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Architecture: Light version (32->64->128->256)
        self.inc = DoubleConv(n_channels, 32)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))

        self.up1 = UpsampleBlock(256, 128)
        self.conv1 = DoubleConv(256, 128)

        self.up2 = UpsampleBlock(128, 64)
        self.conv2 = DoubleConv(128, 64)

        self.up3 = UpsampleBlock(64, 32)
        self.conv3 = DoubleConv(64, 32)

        self.outc = nn.Conv2d(32, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4)
        x = torch.cat([x3, x], dim=1)
        x = self.conv1(x)

        x = self.up2(x)
        x = torch.cat([x2, x], dim=1)
        x = self.conv2(x)

        x = self.up3(x)
        x = torch.cat([x1, x], dim=1)
        x = self.conv3(x)

        logits = self.outc(x)
        return logits


class DecoderEasy(nn.Module):
    def __init__(self, in_channels=768, out_channels=4):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, out_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x):
        return self.model(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + residual
        return self.act(x)


class UpsampleFusionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.up_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.fuse = ResidualConvBlock(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = self.up_proj(x)

        if skip.shape[-2:] != x.shape[-2:]:
            skip = nn.functional.interpolate(skip, size=x.shape[-2:], mode='bilinear', align_corners=False)
        skip = self.skip_proj(skip)

        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class DecoderResidual(nn.Module):
    """
    Deeper embedding decoder with residual blocks and global skip fusion.
    Designed for low-resolution, high-channel embeddings (e.g. C=768).
    """

    def __init__(self, in_channels=768, out_channels=4, widths=(320, 256, 192, 128, 96), dropout=0.1):
        super().__init__()
        if len(widths) != 5:
            raise ValueError("widths must contain exactly 5 values for 4 upsampling stages")

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], kernel_size=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.GELU(),
            ResidualConvBlock(widths[0], widths[0]),
        )

        self.global_skip = nn.Sequential(
            nn.Conv2d(in_channels, widths[-1], kernel_size=1, bias=False),
            nn.BatchNorm2d(widths[-1]),
            nn.GELU(),
        )

        self.up1 = UpsampleFusionBlock(widths[0], widths[1], widths[-1])
        self.up2 = UpsampleFusionBlock(widths[1], widths[2], widths[-1])
        self.up3 = UpsampleFusionBlock(widths[2], widths[3], widths[-1])
        self.up4 = UpsampleFusionBlock(widths[3], widths[4], widths[-1])

        self.head = nn.Sequential(
            ResidualConvBlock(widths[4], widths[4]),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(widths[4], 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, out_channels, kernel_size=1),
        )

    def forward(self, x):
        skip = self.global_skip(x)
        x = self.bottleneck(x)
        x = self.up1(x, skip)
        x = self.up2(x, skip)
        x = self.up3(x, skip)
        x = self.up4(x, skip)
        return self.head(x)


def infer_model_type(n_channels):
    if n_channels == 768:
        return "only_decoder"
    return "lightunet"


def build_model(model_type, n_channels, n_classes):
    selected = model_type.lower()
    if selected in {"decoder", "decoder_easy"}:
        selected = "only_decoder"
    if selected in {"decoder_res", "decoder_residual", "decoder_deep", "res_decoder"}:
        selected = "decoder_residual"
    if selected == "auto":
        selected = infer_model_type(n_channels)

    if selected == "lightunet":
        return LightUNet(n_channels, n_classes), selected
    if selected == "only_decoder":
        return DecoderEasy(in_channels=n_channels, out_channels=n_classes), selected
    if selected == "decoder_residual":
        return DecoderResidual(in_channels=n_channels, out_channels=n_classes), selected

    raise ValueError(
        f"Unknown model_type '{model_type}'. Use one of: auto, lightunet, only_decoder, decoder_residual"
    )