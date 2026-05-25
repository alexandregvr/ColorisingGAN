"""
ColorisingGAN - Réseau de neurones antagonistes pour la colorisation d'images
Ce script entraîne un GAN pour transformer des images en niveaux de gris en images colorées.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from Generator import Generator
from Discriminator import Discriminator
from save_load import (
    get_latest_checkpoint,
    load_checkpoint,
    load_generator_only,
    load_models,
    save_generator_only,
    save_models,
)
import os
import argparse

# Configuration du dispositif (GPU si disponible, sinon CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Argument parsing for training and checkpoint loading
parser = argparse.ArgumentParser(description="ColorisingGAN training and evaluation")
parser.add_argument("--batch-size", type=int, default=16, help="Nombre d'images par batch")
parser.add_argument("--epochs", type=int, default=60, help="Nombre d'époques d'entraînement")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint à charger avant l'entraînement ou le test")
parser.add_argument("--mode", choices=["train", "test", "both"], default="both", help="Mode d'exécution : train, test ou both")
args = parser.parse_args()

# Création des dossiers de sauvegarde s'ils n'existent pas
save_dir = "save_data"
checkpoint_dir = "checkpoints"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)

# =========================================
# Hyperparamètres - Paramètres d'entraînement
# =========================================

batch_size = args.batch_size   # Nombre d'images traitées simultanément
lr = 0.0002                   # Taux d'apprentissage
epochs = args.epochs         # Nombre d'époques d'entraînement
image_size = 128              # Taille des images (128x128 pixels)

# =========================================
# Préparation du Dataset - Chargement et prétraitement des données
# =========================================

# Transformations appliquées aux images :
# 1. Redimensionnement à 128x128 pixels
# 2. Conversion en tenseurs PyTorch (valeurs entre 0 et 1)
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
])

# Chargement du dataset CIFAR-10
# CIFAR-10 contient 60 000 images 32x32 pixels réparties en 10 classes
# Les images seront automatiquement redimensionnées à 128x128
dataset = datasets.CIFAR10(
    root="./data",          # Dossier où stocker les données
    download=True,          # Télécharger si non présent
    transform=transform     # Transformations à appliquer
)

# DataLoader pour charger les données par batches
# shuffle=True : mélanger les données à chaque époque pour éviter le surapprentissage
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# =========================================
# Initialisation des modèles et optimiseurs
# =========================================

# Création des instances du générateur et discriminateur
# Ces classes sont définies dans les fichiers Generator.py et Discriminator.py
generator = Generator().to(device)          # Déplace sur GPU si disponible
discriminator = Discriminator().to(device)  # Déplace sur GPU si disponible

# Fonctions de perte :
# - BCELoss : Binary Cross Entropy Loss pour la classification réel/fake
# - L1Loss : Mean Absolute Error pour mesurer la différence pixel à pixel
adversarial_loss = nn.BCELoss()  # Perte adversarial (réel vs fake)
pixel_loss = nn.L1Loss()         # Perte de reconstruction (différence pixel)

# Optimiseurs Adam avec paramètres spécifiques aux GANs
# betas=(0.5, 0.999) : paramètres momentum recommandés pour les GANs
optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

print("\n" + "="*60)
print("DÉMARRAGE COLORISINGGAN")
print("="*60)
print(f"Mode : {args.mode}")
print(f"Device : {device}")
print(f"Batch size : {batch_size}")
print(f"Epochs : {epochs}")
print(f"Image size : {image_size}x{image_size}")
print(f"Dataset : CIFAR-10 (download=True)")
if args.checkpoint is not None:
    print(f"Checkpoint demandé : {args.checkpoint}")
else:
    print("Checkpoint demandé : aucun (utilisation du dernier checkpoint si présent)")
print("Lancement en cours...\n")

# =========================================
# Boucle d'entraînement principale
# =========================================

if args.mode in ("train", "both"):
    # Boucle sur chaque époque (passage complet sur le dataset)
    for epoch in range(epochs):
        print(f"\n[Époque {epoch + 1}/{epochs}] Début de l'entraînement")

        # Boucle sur chaque batch du dataset
        for i, (imgs, _) in enumerate(loader):

            # =====================================
            # PRÉPARATION DES DONNÉES
            # =====================================

            # Images réelles colorées (cibles pour l'entraînement)
            real_color = imgs.to(device)

        # Conversion des images colorées en niveaux de gris
        # Formule standard de luminance : Y = 0.299*R + 0.587*G + 0.114*B
        gray = (
            0.299 * real_color[:, 0:1] +  # Canal rouge
            0.587 * real_color[:, 1:2] +  # Canal vert
            0.114 * real_color[:, 2:3]    # Canal bleu
        )

        # Étiquettes pour l'entraînement :
        # - valid (1) : pour les vraies images
        # - fake (0) : pour les images générées
        # Taille [batch_size, 1, 15, 15] correspond à la sortie du discriminateur
        valid = torch.ones((imgs.size(0), 1, 15, 15), device=device)
        fake = torch.zeros((imgs.size(0), 1, 15, 15), device=device)

        # =====================================
        # ENTRAÎNEMENT DU GÉNÉRATEUR
        # Objectif : Générer des images colorées réalistes à partir d'images gris
        # =====================================

        # Remise à zéro des gradients du générateur
        optimizer_G.zero_grad()

        # Génération d'images colorées à partir des images grises
        fake_color = generator(gray)

        # Évaluation par le discriminateur : le générateur veut tromper le discriminateur
        # Le discriminateur reçoit l'image grise + l'image colorée générée
        pred_fake = discriminator(gray, fake_color)

        # Perte adversarial : le générateur veut que ses images soient classées comme réelles
        g_adv = adversarial_loss(pred_fake, valid)

        # Perte de reconstruction : différence pixel à pixel entre image générée et réelle
        g_pixel = pixel_loss(fake_color, real_color)

        # Perte totale du générateur : combinaison des deux pertes
        # Le coefficient 100 donne plus d'importance à la qualité visuelle
        g_loss = g_adv + 100 * g_pixel

        # Rétropropagation et mise à jour des poids du générateur
        g_loss.backward()
        optimizer_G.step()

        # =====================================
        # ENTRAÎNEMENT DU DISCRIMINATEUR
        # Objectif : Distinguer les vraies images des images générées
        # =====================================

        # Remise à zéro des gradients du discriminateur
        optimizer_D.zero_grad()

        # Évaluation des vraies images : doivent être classées comme réelles (1)
        pred_real = discriminator(gray, real_color)
        loss_real = adversarial_loss(pred_real, valid)

        # Évaluation des images générées : doivent être classées comme fausses (0)
        # .detach() empêche la propagation des gradients vers le générateur
        pred_fake = discriminator(gray, fake_color.detach())
        loss_fake = adversarial_loss(pred_fake, fake)

        # Perte totale du discriminateur : moyenne des deux pertes
        d_loss = 0.5 * (loss_real + loss_fake)

        # Rétropropagation et mise à jour des poids du discriminateur
        d_loss.backward()
        optimizer_D.step()

        # =====================================
        # LOGGING - Affichage des progrès tous les 100 batches
        # =====================================

        if i % 100 == 0:
            print(
                f"Epoch [{epoch}/{epochs}] "           # Époque actuelle / total
                f"Batch [{i}/{len(loader)}] "          # Batch actuel / total de batches
                f"D loss: {d_loss.item():.4f} "        # Perte du discriminateur
                f"G loss: {g_loss.item():.4f}"         # Perte du générateur
            )

        print(f"[Époque {epoch + 1}/{epochs}] Fin de l'époque — perte G : {g_loss.item():.4f} | perte D : {d_loss.item():.4f}")

        # Sauvegarde des 8 premières images générées de l'époque
        save_image(fake_color[:8], os.path.join(save_dir, f"generated_{epoch + 1}.png"), normalize=True)

        # Sauvegarde complète de l'état d'entraînement à chaque époque
        checkpoint = {
            'epoch': epoch + 1,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'optimizer_G_state_dict': optimizer_G.state_dict(),
            'optimizer_D_state_dict': optimizer_D.state_dict(),
            'g_loss': g_loss.item(),
            'd_loss': d_loss.item()
        }

        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pth")
        torch.save(checkpoint, checkpoint_path)
        print(f"💾 Checkpoint sauvegardé : {checkpoint_path}")

# =========================================
# PHASE DE TEST - Évaluation du modèle entraîné
# =========================================

def test_model(generator, test_loader, num_samples=10):
    """
    Teste le générateur sur des images de validation.
    Compare les images originales, grises, et colorisées générées.

    Args:
        generator: Le modèle générateur entraîné
        test_loader: DataLoader pour les données de test
        num_samples: Nombre d'images à tester
    """
    print("\n" + "="*50)
    print("PHASE DE TEST - Évaluation des performances")
    print("="*50)

    generator.eval()  # Mode évaluation (désactive dropout, batch norm en mode test)

    with torch.no_grad():  # Pas de calcul de gradients pendant le test
        # Récupération d'un batch d'images de test
        test_images, _ = next(iter(test_loader))

        # Sélection des premières images
        test_images = test_images[:num_samples].to(device)

        # Conversion en niveaux de gris (même formule que pendant l'entraînement)
        gray_images = (
            0.299 * test_images[:, 0:1] +
            0.587 * test_images[:, 1:2] +
            0.114 * test_images[:, 2:3]
        )

        # Génération des images colorisées
        generated_images = generator(gray_images)

        # Sauvegarde des résultats pour comparaison visuelle

        # 1. Images originales colorées
        save_image(test_images, os.path.join(save_dir, "test_original.png"),
                  nrow=int(num_samples**0.5), normalize=True)

        # 2. Images converties en gris
        # Répétition du canal gris sur 3 canaux pour visualisation
        gray_rgb = gray_images.repeat(1, 3, 1, 1)
        save_image(gray_rgb, os.path.join(save_dir, "test_gray.png"),
                  nrow=int(num_samples**0.5), normalize=True)

        # 3. Images colorisées par le générateur
        save_image(generated_images, os.path.join(save_dir, "test_generated.png"),
                  nrow=int(num_samples**0.5), normalize=True)

        print(f"✅ Test terminé - {num_samples} images sauvegardées dans {save_dir}/")
        print("   - test_original.png : Images originales")
        print("   - test_gray.png : Images en niveaux de gris")
        print("   - test_generated.png : Images colorisées par le GAN")

# =========================================
# EXÉCUTION DE LA PHASE DE TEST
# =========================================

# Création d'un DataLoader de test séparé (même dataset, mais pas mélangé)
test_dataset = datasets.CIFAR10(
    root="./data",
    download=False,  # Déjà téléchargé pendant l'entraînement
    transform=transform,
    train=False  # Utilise le set de test officiel
)

test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

if args.mode in ("train", "both"):
    if args.checkpoint is not None:
        print("📥 Chargement du checkpoint avant l'entraînement")
        load_checkpoint(args.checkpoint, generator, discriminator, checkpoint_dir, device, optimizer_G, optimizer_D)
    else:
        latest = get_latest_checkpoint(checkpoint_dir)
        if latest is not None:
            print(f"📥 Chargement du dernier checkpoint avant l'entraînement : {latest}")
            load_checkpoint(latest, generator, discriminator, checkpoint_dir, device, optimizer_G, optimizer_D)

if args.mode == "test":
    if args.checkpoint is not None:
        print("📥 Chargement du checkpoint pour le test")
        load_checkpoint(args.checkpoint, generator, discriminator, checkpoint_dir, device, optimizer_G, optimizer_D)
    else:
        latest = get_latest_checkpoint(checkpoint_dir)
        if latest is not None:
            print(f"📥 Chargement du dernier checkpoint pour le test : {latest}")
            load_checkpoint(latest, generator, discriminator, checkpoint_dir, device, optimizer_G, optimizer_D)
        else:
            # Pas de checkpoint trouvé : tenter de charger un modèle sauvegardé existant
            try:
                generator = load_generator_only("generator_only.pth", save_dir, device)
                print("📥 Modèle générateur chargé depuis save_data/generator_only.pth pour le test")
            except FileNotFoundError:
                try:
                    generator, discriminator = load_models("final_model.pth", save_dir, device)
                    print("📥 Modèle complet chargé depuis save_data/final_model.pth pour le test")
                except FileNotFoundError:
                    parser.error("Aucun checkpoint ou modèle sauvegardé trouvé. Sauvegardez un modèle ou utilisez --checkpoint.")

if args.mode in ("test", "both"):
    print("📥 Mode test activé")
    test_model(generator, test_loader, num_samples=16)

if args.mode in ("train", "both"):
    # =========================================
    # SAUVEGARDE FINALE DES MODÈLES
    # =========================================

    print("\n" + "="*50)
    print("SAUVEGARDE FINALE DES MODÈLES ENTRAÎNÉS")
    print("="*50)

    # Sauvegarde complète (modèles + état d'entraînement)
    save_models(generator, discriminator, epochs, g_loss.item(), d_loss.item(), save_dir, image_size, batch_size)

    # Sauvegarde du générateur uniquement (pour utilisation future)
    save_generator_only(generator, save_dir)

    print("✅ Sauvegarde terminée !")
    print("   - Utilisez load_generator_only() pour charger le générateur")
    print("   - Utilisez load_models() pour reprendre l'entraînement")

if args.mode == "test":
    print("✅ Mode test uniquement terminé. Aucun nouvel entraînement sauvegardé.")

# =========================================
# EXEMPLE D'UTILISATION DES FONCTIONS DE SAUVEGARDE
# =========================================

"""
EXEMPLES D'UTILISATION :

1. CHARGER LE GÉNÉRATEUR POUR L'INFERENCE :
   generator = load_generator_only("generator_only.pth")

2. REPRENDRE L'ENTRAÎNEMENT :
   generator, discriminator = load_models("final_model.pth")
   # Puis continuer l'entraînement avec les optimiseurs...

3. CHARGER UN CHECKPOINT SPÉCIFIQUE :
   checkpoint = torch.load("checkpoints/checkpoint_epoch_30.pth")
   generator.load_state_dict(checkpoint['generator_state_dict'])
   discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
   # Reprendre à l'époque checkpoint['epoch']

4. SAUVEGARDER MANUELLEMENT :
   save_generator_only(generator, "mon_generateur.pth")
"""