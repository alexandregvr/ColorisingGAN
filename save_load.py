import os
import torch
from Generator import Generator
from Discriminator import Discriminator


def _state_dict_is_compatible(saved_state_dict, current_state_dict):
    """Vérifie si un state_dict peut être chargé sur le modèle courant."""
    if set(saved_state_dict.keys()) != set(current_state_dict.keys()):
        return False

    for key, value in current_state_dict.items():
        if saved_state_dict[key].shape != value.shape:
            return False

    return True


def _load_state_dict_compatibly(module, saved_state_dict, label):
    """Charge un state_dict si compatible, sinon ignore proprement."""
    current_state_dict = module.state_dict()
    if _state_dict_is_compatible(saved_state_dict, current_state_dict):
        module.load_state_dict(saved_state_dict)
        return True

    print(f"⚠️ {label} incompatible avec l'architecture courante — chargement ignoré.")
    return False


def save_models(generator, discriminator, epoch, g_loss, d_loss, save_dir, image_size, batch_size, filename="final_model.pth"):
    """Sauvegarde les modèles entraînés avec leurs paramètres."""
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'g_loss': g_loss,
        'd_loss': d_loss,
        'model_info': {
            'architecture': 'ColorisingGAN U-Net',
            'dataset': 'CIFAR-10',
            'image_size': image_size,
            'batch_size': batch_size
        }
    }

    torch.save(checkpoint, os.path.join(save_dir, filename))
    print(f"💾 Modèles sauvegardés dans {save_dir}/{filename}")


def load_models(filename, save_dir, device):
    """Charge les modèles sauvegardés."""
    checkpoint = torch.load(os.path.join(save_dir, filename), map_location=device)

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    generator_loaded = _load_state_dict_compatibly(generator, checkpoint['generator_state_dict'], "Générateur")
    discriminator_loaded = _load_state_dict_compatibly(discriminator, checkpoint['discriminator_state_dict'], "Discriminateur")

    if not generator_loaded or not discriminator_loaded:
        raise RuntimeError(f"Modèles incompatibles avec l'architecture courante : {save_dir}/{filename}")

    print(f"📂 Modèles chargés depuis {save_dir}/{filename}")
    print(f"   - Époque: {checkpoint['epoch']}")
    return generator, discriminator


def save_generator_only(generator, save_dir, filename="generator_only.pth"):
    """Sauvegarde uniquement le générateur pour l'inférence."""
    torch.save(generator.state_dict(), os.path.join(save_dir, filename))
    print(f"🎨 Générateur sauvegardé dans {save_dir}/{filename}")


def load_generator_only(filename, save_dir, device):
    """Charge uniquement le générateur pour l'inférence."""
    generator = Generator().to(device)
    saved_state_dict = torch.load(os.path.join(save_dir, filename), map_location=device)
    generator_loaded = _load_state_dict_compatibly(generator, saved_state_dict, "Générateur")

    if not generator_loaded:
        raise RuntimeError(f"Générateur incompatible avec l'architecture courante : {save_dir}/{filename}")

    generator.eval()
    print(f"🎨 Générateur chargé depuis {save_dir}/{filename}")
    return generator


def get_latest_checkpoint(checkpoint_dir):
    """Retourne le dernier checkpoint sauvegardé dans le répertoire donné."""
    if not os.path.isdir(checkpoint_dir):
        return None

    checkpoint_files = [
        os.path.join(checkpoint_dir, name)
        for name in os.listdir(checkpoint_dir)
        if name.startswith("checkpoint_epoch_") and name.endswith(".pth")
    ]
    if not checkpoint_files:
        return None

    def checkpoint_sort_key(path):
        name = os.path.basename(path)
        try:
            epoch_num = int(name.replace("checkpoint_epoch_", "").replace(".pth", ""))
        except ValueError:
            epoch_num = 0
        return (epoch_num, os.path.getmtime(path))

    return max(checkpoint_files, key=checkpoint_sort_key)


def load_checkpoint(checkpoint_path, generator, discriminator, checkpoint_dir, device, optimizer_G=None, optimizer_D=None):
    """Charge un checkpoint complet de l'entraînement."""
    if checkpoint_path is None:
        checkpoint_path = get_latest_checkpoint(checkpoint_dir)
        if checkpoint_path is None:
            raise FileNotFoundError("Aucun checkpoint trouvé dans le dossier checkpoints.")

    if not os.path.isabs(checkpoint_path):
        possible_path = os.path.join(checkpoint_dir, checkpoint_path)
        if os.path.isfile(possible_path):
            checkpoint_path = possible_path

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    generator_compatible = _load_state_dict_compatibly(generator, checkpoint['generator_state_dict'], "Générateur")
    discriminator_compatible = _load_state_dict_compatibly(discriminator, checkpoint['discriminator_state_dict'], "Discriminateur")

    if generator_compatible and optimizer_G is not None and 'optimizer_G_state_dict' in checkpoint:
        optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
    if discriminator_compatible and optimizer_D is not None and 'optimizer_D_state_dict' in checkpoint:
        optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])

    if generator_compatible or discriminator_compatible:
        print(f"📂 Checkpoint chargé depuis {checkpoint_path} (époque {checkpoint.get('epoch', 'inconnue')})")
    else:
        print(f"⚠️ Checkpoint ignoré : {checkpoint_path} est incompatible avec l'architecture courante.")

    return checkpoint
