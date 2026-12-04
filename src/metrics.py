"""Métriques d'évaluation.

Identiques à notebooks/02_baseline_opencv.ipynb.
Images attendues : uint8 (H, W, 3), valeurs 0-255.
"""
import numpy as np
from skimage.metrics import structural_similarity as ssim


def psnr_trou(orig, rest, m):
    """PSNR (dB) calculé uniquement sur les pixels du trou (m == 1)."""
    diff = (orig.astype(np.float32) - rest.astype(np.float32))[m == 1]
    mse = np.mean(diff ** 2)
    return 10 * np.log10(255 ** 2 / mse) if mse > 0 else 100


def ssim_img(orig, rest):
    """SSIM sur l'image entière (couleur)."""
    return ssim(orig, rest, channel_axis=2, data_range=255)


def diversite_trou(propositions, m):
    """Écart moyen entre plusieurs propositions pour une même image, dans le trou.

    propositions : liste de K images uint8 (H, W, 3) ; m : masque (H, W), 1 = trou.
    Renvoie la différence absolue moyenne (échelle 0-255) sur toutes les paires.
    0 = propositions identiques (aucune diversité).
    """
    ecarts = []
    for a in range(len(propositions)):
        for b in range(a + 1, len(propositions)):
            diff = np.abs(propositions[a].astype(np.float32) - propositions[b].astype(np.float32))
            ecarts.append(diff[m == 1].mean())
    return float(np.mean(ecarts))


# ---------------------------------------------------------------------------- LPIPS
# LPIPS = distance « perceptive » : on passe les deux images dans un réseau déjà entraîné (AlexNet)
# et on compare ce qu'il « voit » (contours, textures, formes) au lieu des pixels un par un.
# 0 = identiques pour l'œil ; plus c'est bas, plus les images se ressemblent. Calcul sur l'image entière.

def creer_lpips(device="cpu", reseau="alex"):
    """Charge le modèle LPIPS (paquet `lpips`, réseau AlexNet par défaut, comme dans l'article d'origine)."""
    import lpips
    return lpips.LPIPS(net=reseau, verbose=False).to(device).eval()


def lpips_lot(modele, A, B, device="cpu", batch=64):
    """LPIPS entre deux séries d'images uint8 (N, H, W, 3), image par image. Renvoie un tableau (N,)."""
    import torch
    A, B = np.asarray(A), np.asarray(B)
    sorties = []
    with torch.no_grad():
        for i in range(0, len(A), batch):
            a = torch.from_numpy(A[i:i + batch]).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
            b = torch.from_numpy(B[i:i + batch]).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
            sorties.append(modele(a, b).flatten().cpu().numpy())
    return np.concatenate(sorties)


def diversite_lpips(modele, P, device="cpu", batch=64):
    """Diversité perceptive : LPIPS moyen entre toutes les paires de propositions.

    P : (K, N, H, W, 3) uint8, K propositions pour N images. Renvoie un tableau (N,).
    """
    paires = [lpips_lot(modele, P[a], P[b], device, batch)
              for a in range(len(P)) for b in range(a + 1, len(P))]
    return np.mean(paires, axis=0)
