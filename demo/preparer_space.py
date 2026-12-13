"""Prépare le dossier à envoyer sur Hugging Face Spaces (lien permanent pour la démo, sans GPU).

Utilisation :
    python demo/preparer_space.py --modeles DOSSIER_DES_PT [--sortie build/space]

DOSSIER_DES_PT doit contenir gan_v2_meilleur.pt, vqvae_v1_vqvae.pt et vqvae_v1_pixelcnn.pt
(sorties des notebooks Kaggle 03b et 04). Le dossier produit (build/ est ignoré par Git) contient :
    README.md         page de présentation + réglages du Space (SDK Gradio)
    app.py            point d'entrée lancé par Hugging Face
    requirements.txt  paquets Python (PyTorch version processeur)
    demo/atelier.py   copie de demo/app.py
    src/              copie du code du projet (modèles, masques, mesures)
    modeles/          les 3 fichiers .pt
Aucune image du dataset n'est copiée (elles ne doivent pas être redistribuées).
"""
import argparse
import os
import shutil

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
FICHIERS_PT = ["gan_v2_meilleur.pt", "vqvae_v1_vqvae.pt", "vqvae_v1_pixelcnn.pt"]

README = """---
title: Atelier de restauration de zellige
emoji: 🧩
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
short_description: Inpainting de zellige - 4 propositions par Telea, GAN, PixelCNN
---

# Atelier de restauration de zellige

Projet « Restaurer le patrimoine par inpainting » — KORCHI Aya, BELBIAD Meryem Marjana, AZOUGAGH Younes.

Chargez une photo de zellige, marquez la zone abîmée (au pinceau ou avec un trou automatique), choisissez une méthode
(**Telea**, **GAN v2** ou **VQ-VAE + PixelCNN**) et comparez **4 propositions** de restauration.
Les images sont traitées en 128 × 128, la taille d'entraînement des modèles.

Cette version tourne **sans GPU** : Telea et le GAN sont instantanés, le VQ-VAE + PixelCNN prend de quelques secondes
à environ une minute.

> ⚠️ Ces images sont des propositions plausibles, pas une reconstitution historique.

Code, rapport et résultats : https://github.com/ayakorchi1/inpainting-patrimoine
"""

APP = '''"""Point d'entrée Hugging Face Spaces : lance l'atelier de demo/atelier.py avec les modèles de modeles/."""
import os
import sys

import torch

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(ICI, "demo"))
torch.set_num_threads(max(1, os.cpu_count() or 1))

import atelier  # noqa: E402

modeles = atelier.Modeles([os.path.join(ICI, "modeles")])
print("Méthodes disponibles :", modeles.disponibles(), "| appareil :", modeles.device)
demo = atelier.creer_interface(modeles)

if __name__ == "__main__":
    demo.launch()
'''

REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
numpy
opencv-python-headless
scikit-image
pandas
pyyaml
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeles", required=True, help="dossier contenant les 3 fichiers .pt")
    p.add_argument("--sortie", default=os.path.join(RACINE, "build", "space"))
    a = p.parse_args()

    manquants = [f for f in FICHIERS_PT if not os.path.exists(os.path.join(a.modeles, f))]
    if manquants:
        raise SystemExit(f"Fichiers manquants dans {a.modeles} : {manquants}")

    if os.path.exists(a.sortie):
        shutil.rmtree(a.sortie)
    os.makedirs(os.path.join(a.sortie, "demo"))
    os.makedirs(os.path.join(a.sortie, "modeles"))
    shutil.copytree(os.path.join(RACINE, "src"), os.path.join(a.sortie, "src"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ICI, "app.py"), os.path.join(a.sortie, "demo", "atelier.py"))
    for f in FICHIERS_PT:
        shutil.copy(os.path.join(a.modeles, f), os.path.join(a.sortie, "modeles", f))
    for nom, texte in [("README.md", README), ("app.py", APP), ("requirements.txt", REQUIREMENTS)]:
        with open(os.path.join(a.sortie, nom), "w", encoding="utf-8") as fichier:
            fichier.write(texte)
    print("Dossier prêt :", a.sortie)


if __name__ == "__main__":
    main()
