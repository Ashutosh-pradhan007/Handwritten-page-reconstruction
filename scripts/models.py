# models.py
import torch
import torch.nn as nn

# --- helper blocks ---
def conv_block(in_c, out_c, kernel=4, stride=2, padding=1, batchnorm=True):
    layers = [nn.Conv2d(in_c, out_c, kernel, stride, padding, bias=False)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)

def deconv_block(in_c, out_c, kernel=4, stride=2, padding=1, batchnorm=True, dropout=False):
    layers = [nn.ConvTranspose2d(in_c, out_c, kernel, stride, padding, bias=False)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_c))
    if dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)

# --- UNet generator (pix2pix style) ---
class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, ngf=64):
        super().__init__()
        # encoder
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, ngf, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True))  # no BN on first
        self.enc2 = conv_block(ngf, ngf*2)
        self.enc3 = conv_block(ngf*2, ngf*4)
        self.enc4 = conv_block(ngf*4, ngf*8)
        self.enc5 = conv_block(ngf*8, ngf*8)
        self.enc6 = conv_block(ngf*8, ngf*8)
        self.enc7 = conv_block(ngf*8, ngf*8)
        self.enc8 = conv_block(ngf*8, ngf*8, batchnorm=False)  # bottleneck

        # decoder (transpose conv) with skip connections
        self.dec1 = deconv_block(ngf*8, ngf*8, dropout=True)
        self.dec2 = deconv_block(ngf*16, ngf*8, dropout=True)
        self.dec3 = deconv_block(ngf*16, ngf*8, dropout=True)
        self.dec4 = deconv_block(ngf*16, ngf*8)
        self.dec5 = deconv_block(ngf*16, ngf*4)
        self.dec6 = deconv_block(ngf*8, ngf*2)
        self.dec7 = deconv_block(ngf*4, ngf)
        self.dec8 = nn.Sequential(
            nn.ConvTranspose2d(ngf*2, out_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        e1 = self.enc1(x)   # 128
        e2 = self.enc2(e1)  # 64
        e3 = self.enc3(e2)  # 32
        e4 = self.enc4(e3)  # 16
        e5 = self.enc5(e4)  # 8
        e6 = self.enc6(e5)  # 4
        e7 = self.enc7(e6)  # 2
        e8 = self.enc8(e7)  # 1

        d1 = self.dec1(e8); d1 = torch.cat([d1, e7], dim=1)
        d2 = self.dec2(d1); d2 = torch.cat([d2, e6], dim=1)
        d3 = self.dec3(d2); d3 = torch.cat([d3, e5], dim=1)
        d4 = self.dec4(d3); d4 = torch.cat([d4, e4], dim=1)
        d5 = self.dec5(d4); d5 = torch.cat([d5, e3], dim=1)
        d6 = self.dec6(d5); d6 = torch.cat([d6, e2], dim=1)
        d7 = self.dec7(d6); d7 = torch.cat([d7, e1], dim=1)
        out = self.dec8(d7)
        return out

# --- PatchGAN Discriminator ---
class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels=6, ndf=64):
        super().__init__()
        # input is concat(input,image) => in_channels usually 6 (3+3)
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, ndf, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),  # no BN first
            conv_block(ndf, ndf*2, batchnorm=True),
            conv_block(ndf*2, ndf*4, batchnorm=True),
            conv_block(ndf*4, ndf*8, kernel=4, stride=1, padding=1, batchnorm=True),
            nn.Conv2d(ndf*8, 1, kernel_size=4, stride=1, padding=1)  # output logits
        )

    def forward(self, x):
        return self.model(x)
