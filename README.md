# README - ColorisingGAN

## Objectif

Ce projet entraîne un GAN pour transformer une image en niveaux de gris en une image colorée.

Le modèle est composé de :

- un **générateur** qui produit une image RGB à partir d’une image grise
- un **discriminateur** qui tente de distinguer les images réelles des images générées

L’objectif est d’obtenir une colorisation réaliste tout en restant fidèle à l’image d’entrée.

---

## Architecture actuelle

### Générateur

Le générateur a été enrichi pour mieux conserver les détails de structure et améliorer la reconstruction des couleurs.

Il est désormais basé sur une **U-Net améliorée** avec :

- plusieurs niveaux d’encodeur
- un bottleneck plus profond
- des **connexions de saut** entre l’encodeur et le décodeur
- une sortie **Sigmoid**, donc compatible avec des images normalisées dans $[0, 1]$

Le générateur est implémenté dans [Generator.py](Generator.py).

### Discriminateur

Le discriminateur reste un **PatchGAN**.

Il reçoit :

1. l’image en niveaux de gris
2. l’image colorée réelle ou générée

Il concatène les deux entrées et renvoie une carte de probabilité de taille `15 x 15` pour évaluer si chaque patch est réel.

Le discriminateur est implémenté dans [Discriminator.py](Discriminator.py).

---

## Flux d’entraînement

Le script principal est [main.py](main.py).

### 1. Prétraitement des données

Les images CIFAR-10 sont chargées et redimensionnées à `128 x 128`.

Pour chaque image RGB réelle :

- on calcule sa version en gris avec la formule de luminance :

$$Y = 0.299R + 0.587G + 0.114B$$

- on alimente le générateur avec cette image grise
- on alimente le discriminateur avec la paire `(gris, couleur)`

### 2. Entraînement du générateur

La perte totale du générateur est :

$$L_G = L_{adv} + 100 \times L_{pixel}$$

- `L_adv` : pousse le générateur à produire des images perçues comme réelles
- `L_pixel` : encourage la fidélité pixel à pixel avec une perte `L1`

### 3. Entraînement du discriminateur

Le discriminateur apprend à distinguer :

- les vraies paires `(gris, couleur réelle)`
- les fausses paires `(gris, couleur générée)`

Il utilise une perte BCE.

---

## Organisation des fichiers

### Scripts principaux

- [main.py](main.py) : entraînement, test, gestion des checkpoints et des sauvegardes
- [save_load.py](save_load.py) : fonctions de sauvegarde et de chargement des modèles
- [Generator.py](Generator.py) : générateur U-Net amélioré
- [Discriminator.py](Discriminator.py) : discriminateur PatchGAN
- [inference_example.py](inference_example.py) : exemple d’inférence

### Dossiers de sortie

- `save_data/` : modèles sauvegardés et images de test
- `checkpoints/` : checkpoints sauvegardés à chaque époque
- `results/` : images générées pour l’inférence

### Fichiers principaux

- `save_data/final_model.pth` : générateur + discriminateur
- `save_data/generator_only.pth` : générateur prêt pour l’inférence
- `checkpoints/checkpoint_epoch_1.pth`, `checkpoint_epoch_2.pth`, ... : snapshots de l’entraînement
- `save_data/generated_1.png`, `save_data/generated_2.png`, ... : premières images générées par époque

---

## Checkpoints et reprise d’entraînement

Le script sauvegarde désormais **un checkpoint à chaque époque**.

En plus du checkpoint par époque, le script peut aussi sauvegarder :

- un modèle complet final dans `save_data/final_model.pth`
- un générateur seul dans `save_data/generator_only.pth`

### Comportement au lancement

- si `--checkpoint` est fourni, il est chargé explicitement
- sinon, le script tente de charger le **dernier checkpoint disponible**
- si le checkpoint est incompatible avec l’architecture courante, il est ignoré proprement et l’entraînement continue sur le modèle actuel

---

## Exécution

### Entraîner

```bash
python main.py --mode train
```

### Tester avec le dernier checkpoint disponible

```bash
python main.py --mode test
```

### Entraîner puis tester

```bash
python main.py --mode both
```

### Tester un checkpoint précis

```bash
python main.py --mode test --checkpoint checkpoints/checkpoint_epoch_20.pth
```

### Réduire le nombre d’époques

```bash
python main.py --mode train --epochs 2
```

---

## Inference

Le script [inference_example.py](inference_example.py) montre comment :

1. charger un générateur sauvegardé
2. convertir une image en niveaux de gris
3. générer une version colorisée
4. sauvegarder le résultat dans `results/`

### Fonctionnement attendu

- `load_generator_only()` est utilisé dans [main.py](main.py)
- `load_and_test_generator()` et `colorize_custom_image()` sont disponibles dans [inference_example.py](inference_example.py)

---

## Pourquoi le nouveau générateur est plus performant

La version mise à jour améliore la qualité du générateur parce qu’elle :

- conserve mieux les contours et les textures grâce aux connexions de saut
- produit des sorties compatibles avec les images normalisées dans $[0,1]$
- a plus de capacité pour reconstruire les canaux RGB à haute résolution

---

## Mini-guide de dépannage

- **Je ne vois pas de checkpoint** : vérifie que `checkpoints/` existe bien et que l’entraînement a bien terminé l’époque courante.
- **Le script charge un ancien checkpoint** : il essaie automatiquement le dernier checkpoint disponible, mais un modèle incompatible avec l’architecture courante est ignoré.
- **Je veux vérifier rapidement la qualité** : utilise `--mode test` après quelques époques.

---

## Schéma du flux de données

```text
Image RGB réelle
        |
        v
Calcul du canal gris (Y = 0.299R + 0.587G + 0.114B)
        |
        v
Générateur -> image RGB prédite
        |
        +-----------------------------+
                                      |
                                      v
                         Discriminateur
                           /        \
                          /          \
                    vrai / faux      vrai / faux
                        /              \
                       v                v
                paire réelle        paire générée
```

---

## Notes utiles

- Le script affiche maintenant un message explicite au démarrage avec le mode, le device, le batch size et le nombre d’époques.
- Chaque époque affiche un message de fin et sauvegarde son checkpoint associé.
- Les sorties visuelles par époque sont enregistrées dans `save_data/` sous forme de `generated_X.png`.
