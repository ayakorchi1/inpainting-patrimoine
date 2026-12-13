"""Démo Gradio : « Atelier de restauration de zellige ».

On charge une photo de zellige, on marque la zone abîmée (au pinceau ou avec un trou du protocole de test),
on choisit une méthode, et l'application renvoie 4 propositions de restauration.

Méthodes :
  - Telea (OpenCV)      : toujours disponible, aucune dépendance à un modèle entraîné.
  - GAN v2              : fichier `gan_v2_meilleur.pt` (sortie du notebook 03b).
  - VQ-VAE + PixelCNN   : fichiers `vqvae_v1_vqvae.pt` et `vqvae_v1_pixelcnn.pt` (sortie du notebook 04).

Lancement :
  python demo/app.py --modeles DOSSIER [--exemples zellige_128.npz] [--partager]
Sur Kaggle : voir notebooks/05_demo_gradio.ipynb (cherche les modèles tout seul dans /kaggle/input).
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from src.masks import creer_masque          # noqa: E402
from src.metrics import diversite_trou      # noqa: E402

TAILLE = 128          # taille sur laquelle les modèles ont été entraînés
N_PROP = 4
AVERTISSEMENT = ("Ces images sont des propositions plausibles, pas une reconstitution historique. "
                 "La zone effacée est perdue : aucune méthode ne peut retrouver le motif exact.")
FICHIERS = {"gan": "gan_v2_meilleur.pt", "vq": "vqvae_v1_vqvae.pt", "pcnn": "vqvae_v1_pixelcnn.pt"}


# ============================================================================ Préparation des images

def preparer_image(img):
    """Image RGB quelconque (H, W, 3 ou 4) -> carré central 128×128 uint8 RGB (bicubique, comme les données)."""
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3].astype(np.uint8)
    h, w = img.shape[:2]
    c = min(h, w)
    y, x = (h - c) // 2, (w - c) // 2
    carre = img[y:y + c, x:x + c]
    interp = cv2.INTER_AREA if c > TAILLE else cv2.INTER_CUBIC
    return cv2.resize(carre, (TAILLE, TAILLE), interpolation=interp)


def masque_depuis_calques(calques, forme):
    """Calques du pinceau Gradio (RGBA) -> masque 128×128 uint8, 1 = pixel effacé.

    Le calque est découpé et réduit exactement comme l'image (carré central puis 128×128).
    """
    m = np.zeros(forme[:2], np.uint8)
    for c in calques or []:
        c = np.asarray(c)
        if c.ndim == 3 and c.shape[2] == 4:
            m |= (c[..., 3] > 0).astype(np.uint8)
        elif c.ndim >= 2:
            m |= (c.reshape(*c.shape[:2], -1).max(-1) > 0).astype(np.uint8)
    h, w = m.shape
    c = min(h, w)
    y, x = (h - c) // 2, (w - c) // 2
    m = m[y:y + c, x:x + c].astype(np.float32)
    return (cv2.resize(m, (TAILLE, TAILLE), interpolation=cv2.INTER_AREA) > 0.25).astype(np.uint8)


def image_abimee(img, m):
    """Image avec la zone effacée en blanc (ce que voient les modèles, en plus du masque)."""
    a = img.copy()
    a[m == 1] = 255
    return a


def agrandir(img, facteur=3):
    """Agrandissement pour l'affichage seulement (les calculs restent en 128×128)."""
    return cv2.resize(img, None, fx=facteur, fy=facteur, interpolation=cv2.INTER_NEAREST)


# ============================================================================ Modèles

def chercher(nom, dossiers):
    """Cherche un fichier par son nom dans une liste de dossiers (récursivement). Renvoie le chemin ou None."""
    for d in dossiers:
        if d and os.path.isdir(d):
            trouves = sorted(glob.glob(os.path.join(d, "**", nom), recursive=True))
            if trouves:
                return trouves[0]
    return None


class Modeles:
    """Charge ce qui est disponible. Une méthode sans fichier est simplement indisponible (pas de plantage)."""

    def __init__(self, dossiers, device=None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.G = self.vq = self.pcnn = self.cfg_vq = None
        self.etat = {}
        chemin = chercher(FICHIERS["gan"], dossiers)
        if chemin:
            from src.train_gan import charger_generateur
            self.G, _ = charger_generateur(chemin, self.device)
            self.etat["GAN v2"] = chemin
        cv, cp = chercher(FICHIERS["vq"], dossiers), chercher(FICHIERS["pcnn"], dossiers)
        if cv and cp and os.path.dirname(cv) == os.path.dirname(cp):
            from src.train_vqvae import charger_modeles
            self.vq, self.pcnn, self.cfg_vq = charger_modeles(os.path.dirname(cv), "vqvae_v1", self.device)
            self.etat["VQ-VAE + PixelCNN"] = os.path.dirname(cv)

    def disponibles(self):
        return ["Telea (OpenCV)"] + [m for m in ("GAN v2", "VQ-VAE + PixelCNN") if m in self.etat]


def proposer(modeles, img, m, methode, graine=0, temperature=0.7):
    """4 propositions (liste d'images uint8 128×128) pour une image et un masque. Renvoie (propositions, ms)."""
    t0 = time.time()
    if methode == "Telea (OpenCV)":
        une = cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA)              # même réglage que la baseline (notebook 02)
        props = [une] * N_PROP                                         # méthode déterministe : 4 fois la même
    elif methode == "GAN v2":
        from src.train_gan import completer
        props = [completer(modeles.G, img[None], m[None], graine=graine * N_PROP + k,
                           device=modeles.device)[0] for k in range(N_PROP)]
    elif methode == "VQ-VAE + PixelCNN":
        from src.train_vqvae import completer
        cfg = modeles.cfg_vq
        P = completer(modeles.vq, modeles.pcnn, img[None], m[None], graine=graine, n_propositions=N_PROP,
                      batch=1, device=modeles.device, temperature=temperature,
                      marge=cfg["pixelcnn"]["marge_latente"], preremplissage=cfg["evaluation"]["preremplissage"],
                      rapide=True)
        props = [P[k][0] for k in range(N_PROP)]
    else:
        raise ValueError(f"Méthode inconnue ou indisponible : {methode}")
    if modeles is not None and modeles.device == "cuda":
        import torch
        torch.cuda.synchronize()
    return props, (time.time() - t0) * 1000


def zone_preset(type_, pourcent, graine):
    """Trou du protocole de test (central / carré / irrégulier) — le même générateur que les masques de test."""
    rng = np.random.default_rng(graine)
    return creer_masque(type_, pourcent / 100, rng, TAILLE)


# ============================================================================ Interface

TYPES_ZONE = {"Dessinée au pinceau": None, "Trou central": "central", "Trou carré (position au hasard)": "carre",
              "Fissures (irrégulier)": "irregulier"}


def creer_interface(modeles, exemples=None):
    import gradio as gr

    methodes = modeles.disponibles()
    absentes = [m for m in ("GAN v2", "VQ-VAE + PixelCNN") if m not in methodes]

    def restaurer(editeur, zone, pourcent, methode, graine, temperature):
        if editeur is None or editeur.get("background") is None:
            raise gr.Error("Chargez d'abord une photo (ou choisissez un exemple).")
        fond = np.asarray(editeur["background"])
        img = preparer_image(fond)
        graine = int(graine or 0)
        if TYPES_ZONE[zone] is None:
            m = masque_depuis_calques(editeur.get("layers"), fond.shape)
            if m.sum() == 0:
                raise gr.Error("Aucune zone peinte : passez le pinceau sur la zone abîmée, "
                               "ou choisissez un trou central / carré / fissures.")
        else:
            m = zone_preset(TYPES_ZONE[zone], pourcent, graine)
        props, ms = proposer(modeles, img, m, methode, graine, temperature)
        div = diversite_trou(props, m)
        texte = (f"**{methode}** · zone abîmée : {100 * m.mean():.0f} % de l'image · "
                 f"temps : {ms:.0f} ms pour 4 propositions ({ms / N_PROP:.0f} ms chacune, sur {modeles.device}) · "
                 f"diversité entre les 4 : {div:.1f} / 255")
        if methode == "Telea (OpenCV)":
            texte += "\n\nTelea est déterministe : les 4 propositions sont identiques (diversité 0)."
        galerie = [(agrandir(p), f"Proposition {k + 1}") for k, p in enumerate(props)]
        return agrandir(image_abimee(img, m)), galerie, texte

    def charger_exemple(i):
        if exemples is None:
            return None
        img = exemples[int(i) % len(exemples)]
        return {"background": agrandir(img, 4), "layers": [], "composite": agrandir(img, 4)}

    with gr.Blocks(title="Atelier de restauration de zellige") as demo:
        gr.Markdown("# Atelier de restauration de zellige\n"
                    "Marquez la zone abîmée, choisissez une méthode, et comparez **4 restaurations possibles**. "
                    "Les images sont traitées en 128 × 128 (taille d'entraînement des modèles).")
        with gr.Row():
            with gr.Column(scale=5):
                editeur = gr.ImageEditor(label="1. Photo et zone abîmée (peignez en blanc)", type="numpy",
                                         brush=gr.Brush(colors=["#ffffff"], color_mode="fixed", default_size=24),
                                         eraser=gr.Eraser(default_size=24), sources=["upload", "clipboard"],
                                         layers=False, height=420)
                if exemples is not None:
                    with gr.Row():
                        num = gr.Slider(0, len(exemples) - 1, value=min(5, len(exemples) - 1), step=1,
                                        label="Exemple : image de test n°")
                        bouton_ex = gr.Button("Charger l'exemple")
                    bouton_ex.click(charger_exemple, num, editeur)
                zone = gr.Radio(list(TYPES_ZONE), value="Dessinée au pinceau", label="Zone abîmée")
                pourcent = gr.Slider(5, 45, value=20, step=5, label="Taille du trou (si trou automatique), en %")
            with gr.Column(scale=4):
                # Sans GPU, on propose d'abord le GAN (instantané) plutôt que le PixelCNN (plusieurs minutes)
                defaut = "GAN v2" if modeles.device == "cpu" and "GAN v2" in methodes else methodes[-1]
                methode = gr.Radio(methodes, value=defaut, label="2. Méthode")
                if absentes:
                    gr.Markdown(f"*Indisponible (modèle non trouvé) : {', '.join(absentes)}.*")
                if modeles.device == "cpu" and "VQ-VAE + PixelCNN" in methodes:
                    gr.Markdown("*Cette version tourne sans GPU : le VQ-VAE + PixelCNN est lent, car il tire les "
                                "tesselles une par une. Comptez 1 à 2 minutes pour un trou de 20 %, et environ "
                                "2 fois plus pour 40 %. Telea et le GAN répondent en moins d'une seconde.*")
                graine = gr.Number(value=0, precision=0, label="Graine (même graine = mêmes propositions)")
                temperature = gr.Slider(0.3, 1.2, value=0.7, step=0.1,
                                        label="Température (VQ-VAE + PixelCNN seulement : bas = plus sage)")
                bouton = gr.Button("Proposer 4 restaurations", variant="primary")
                abimee = gr.Image(label="Image abîmée (ce que reçoit le modèle)", interactive=False, height=260)
        galerie = gr.Gallery(label="3. Quatre propositions", columns=4, height="auto", object_fit="contain")
        infos = gr.Markdown()
        gr.Markdown(f"> ⚠️ {AVERTISSEMENT}")
        bouton.click(restaurer, [editeur, zone, pourcent, methode, graine, temperature], [abimee, galerie, infos])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeles", nargs="*", default=["/kaggle/input", "/kaggle/working", "modeles"],
                   help="dossiers où chercher les fichiers .pt")
    p.add_argument("--exemples", default=None, help="zellige_128.npz (images de test proposées en exemple)")
    p.add_argument("--partager", action="store_true", help="lien public temporaire (utile sur Kaggle/Colab)")
    a = p.parse_args()
    modeles = Modeles(a.modeles)
    print("Méthodes disponibles :", modeles.disponibles(), "| appareil :", modeles.device)
    exemples = np.load(a.exemples)["test"] if a.exemples else None
    creer_interface(modeles, exemples).launch(share=a.partager)


if __name__ == "__main__":
    main()
