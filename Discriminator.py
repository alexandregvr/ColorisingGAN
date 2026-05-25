"""
Discriminateur du ColorisingGAN - Architecture PatchGAN
Le discriminateur évalue si une paire image-grise/image-colorée est réelle ou générée.
Il utilise une architecture PatchGAN pour une évaluation locale de l'image.
"""

import torch
import torch.nn as nn

# =========================================
# Discriminateur PatchGAN pour l'évaluation des paires image-grise/image-colorée
# =========================================

class Discriminator(nn.Module):
    """
    Discriminateur qui évalue la qualité des images colorées générées.
    Utilise une architecture PatchGAN : évaluation locale plutôt que globale.
    """

    def __init__(self):
        """
        Initialisation du discriminateur avec couches convolutives successives.
        """
        super().__init__()

        # Architecture séquentielle : 4 couches de convolution + projection 1x1
        self.model = nn.Sequential(
            # Couche 1 : [batch, 4, 128, 128] -> [batch, 64, 64, 64]
            nn.Conv2d(4, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            # Couche 2 : [batch, 64, 64, 64] -> [batch, 128, 32, 32]
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # Couche 3 : [batch, 128, 32, 32] -> [batch, 256, 16, 16]
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # Projection 1x1 : enrichit les features avant la décision finale
            nn.Conv2d(256, 512, 1, 1, 0),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            # Couche finale : [batch, 512, 16, 16] -> [batch, 1, 15, 15]
            nn.Conv2d(512, 1, 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, gray, color):
        """
        Propagation avant : évaluation d'une paire image-grise/image-colorée

        Args:
            gray (torch.Tensor): Image en niveaux de gris, shape [batch_size, 1, 128, 128]
            color (torch.Tensor): Image colorée (réelle ou générée), shape [batch_size, 3, 128, 128]

        Returns:
            torch.Tensor: Carte de probabilités, shape [batch_size, 1, 15, 15]
                         Chaque valeur représente la probabilité que le patch correspondant soit réel
        """
        # Concaténation des canaux : [gris, rouge, vert, bleu]
        x = torch.cat([gray, color], dim=1)  # dim=1 pour concaténer sur les canaux

        # Passage dans le modèle convolutif
        return self.model(x)
