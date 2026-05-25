"""
Générateur du ColorisingGAN - Architecture U-Net enrichie.
Le générateur prend une image en niveaux de gris et produit une image colorée.
L'architecture combine un encodeur multi-échelle avec des connexions de saut
pour conserver les détails structurels et améliorer la reconstruction des couleurs.
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """Générateur U-Net amélioré pour la colorisation d'images."""

    def __init__(self):
        super().__init__()

        # Encodeur : réduction progressive de la résolution
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Bottleneck : représentation cachée à très basse résolution
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Décodeur : remontée progressive + concaténation des skips
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(512, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(128, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """Propagation avant du générateur."""
        skip1 = self.enc1(x)       # 64x64x64
        skip2 = self.enc2(skip1)   # 32x32x128
        skip3 = self.enc3(skip2)   # 16x16x256
        x = self.enc4(skip3)       # 8x8x512
        x = self.bottleneck(x)     # 8x8x512

        x = self.up1(x)            # 16x16x256
        x = torch.cat([x, skip3], dim=1)

        x = self.up2(x)            # 32x32x128
        x = torch.cat([x, skip2], dim=1)

        x = self.up3(x)            # 64x64x64
        x = torch.cat([x, skip1], dim=1)

        x = self.up4(x)            # 128x128x3
        return x
