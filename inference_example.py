"""
Script d'exemple pour utiliser les modèles ColorisingGAN sauvegardés
Montre comment charger et utiliser un générateur entraîné pour coloriser des images.
"""

import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os

# Import des classes (assurez-vous que Generator.py est dans le même dossier)
from Generator import Generator

def load_and_test_generator(model_path="save_data/generator_only.pth"):
    """
    Charge un générateur sauvegardé et le teste sur une image exemple.

    Args:
        model_path: Chemin vers le modèle sauvegardé
    """
    # Configuration du dispositif
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Chargement du générateur
    generator = Generator().to(device)
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()

    print(f"🎨 Générateur chargé depuis {model_path}")

    # Transformation pour les images (même que pendant l'entraînement)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    # Chargement d'une image exemple (vous pouvez changer le chemin)
    # Ici on utilise une image du dataset CIFAR-10 pour l'exemple
    from torchvision import datasets
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=False, transform=transform)
    test_image, _ = test_dataset[0]  # Première image du set de test

    # Ajout d'une dimension batch et envoi sur le device
    test_image = test_image.unsqueeze(0).to(device)

    # Conversion en niveaux de gris
    gray_image = (
        0.299 * test_image[:, 0:1] +
        0.587 * test_image[:, 1:2] +
        0.114 * test_image[:, 2:3]
    )

    # Génération de l'image colorisée
    with torch.no_grad():
        generated_image = generator(gray_image)

    # Sauvegarde des résultats
    os.makedirs("results", exist_ok=True)

    # Image originale
    save_image(test_image, "results/original.png", normalize=True)

    # Image en gris (répétée sur 3 canaux pour la visualisation)
    gray_rgb = gray_image.repeat(1, 3, 1, 1)
    save_image(gray_rgb, "results/gray.png", normalize=True)

    # Image générée
    save_image(generated_image, "results/generated.png", normalize=True)

    print("✅ Images sauvegardées dans le dossier 'results/'")
    print("   - original.png : Image originale")
    print("   - gray.png : Version en niveaux de gris")
    print("   - generated.png : Image colorisée par le GAN")

def colorize_custom_image(image_path, model_path="save_data/generator_only.pth"):
    """
    Colorise une image personnalisée.

    Args:
        image_path: Chemin vers l'image à coloriser
        model_path: Chemin vers le modèle générateur
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Chargement du modèle
    generator = Generator().to(device)
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()

    # Chargement et prétraitement de l'image
    image = Image.open(image_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    image_tensor = transform(image).unsqueeze(0).to(device)

    # Conversion en niveaux de gris
    gray_tensor = (
        0.299 * image_tensor[:, 0:1] +
        0.587 * image_tensor[:, 1:2] +
        0.114 * image_tensor[:, 2:3]
    )

    # Génération
    with torch.no_grad():
        colored_tensor = generator(gray_tensor)

    # Sauvegarde
    os.makedirs("results", exist_ok=True)
    save_image(colored_tensor, f"results/colorized_{os.path.basename(image_path)}", normalize=True)

    print(f"✅ Image colorisée sauvegardée : results/colorized_{os.path.basename(image_path)}")

if __name__ == "__main__":
    print("🎨 ColorisingGAN - Utilisation des modèles sauvegardés")
    print("="*60)

    # Test avec une image du dataset
    print("\n1. Test sur une image du dataset CIFAR-10 :")
    load_and_test_generator()

    # Exemple d'utilisation avec une image personnalisée :
    # print("\n2. Colorisation d'une image personnalisée :")
    # colorize_custom_image("chemin/vers/votre/image.jpg")

    print("\n📝 Pour utiliser avec vos propres images, décommentez la ligne ci-dessus")
    print("   et remplacez le chemin par le vôtre.")
