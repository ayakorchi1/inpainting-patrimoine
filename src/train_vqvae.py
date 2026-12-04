"""VQ-VAE + PixelCNN : entraînement en deux temps, puis complétion des trous.

Étape 1 — VQ-VAE (`entrainer_vqvae`) : apprend à résumer une image 128x128 en une grille 32x32 de codes
          et à la redessiner. Perte = erreur de reconstruction (MSE) + beta * engagement.
Étape 2 — PixelCNN (`entrainer_pixelcnn`) : apprend, sur les grilles de codes des images d'entraînement,
          à deviner les codes d'un trou à partir des codes connus. Perte = entropie croisée dans le trou.
Complétion (`completer`) : image abîmée -> pré-remplissage Telea -> codes -> codes du trou tirés au hasard
          un par un par le PixelCNN -> décodage -> on garde les pixels connus d'origine, et le résultat dans le trou.

Utilisation (notebook Kaggle) :
    from src.train_vqvae import entrainer_vqvae, entrainer_pixelcnn, charger_modeles, completer
    entrainer_vqvae("configs/vqvae_pixelcnn.yaml", chemin_npz)
    entrainer_pixelcnn("configs/vqvae_pixelcnn.yaml", chemin_npz)

Fichiers produits dans `sorties.dossier` (/kaggle/working, jamais dans Git), avec exp = `experience` :
  {exp}_vqvae.pt, {exp}_pixelcnn.pt           meilleurs modèles
  historique_{exp}_vqvae.csv                  pertes, codes utilisés, PSNR/SSIM de reconstruction (validation)
  historique_{exp}_pixelcnn.csv               perte d'entraînement et de validation
  memoire_gpu_{exp}.json                      pic de mémoire GPU de chaque étape (limite 12 Go)
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import ZelligeDataset, vers_tenseur, vers_uint8
from src.masks import creer_masque, masque_aleatoire
from src.metrics import psnr_trou, ssim_img
from src.models.gan import compter_parametres
from src.models.pixelcnn import creer_pixelcnn
from src.models.vqvae import creer_vqvae
from src.train_gan import charger_config, fixer_graine

FACTEUR = 4                                                         # 128 pixels -> 32 cases de codes


def noms_fichiers(exp):
    return {"vqvae": f"{exp}_vqvae.pt", "pixelcnn": f"{exp}_pixelcnn.pt",
            "historique_vqvae": f"historique_{exp}_vqvae.csv",
            "historique_pixelcnn": f"historique_{exp}_pixelcnn.csv",
            "memoire": f"memoire_gpu_{exp}.json"}


def _preparer(chemin_config, dossier, device):
    cfg = charger_config(chemin_config)
    dossier = dossier or cfg["sorties"]["dossier"]
    os.makedirs(dossier, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fixer_graine(cfg["graine"])
    return cfg, dossier, device, noms_fichiers(cfg["experience"])


def _noter_memoire(chemin, etape, infos):
    """Ajoute les infos d'une étape (vqvae ou pixelcnn) au fichier JSON de mémoire GPU."""
    tout = {}
    if os.path.exists(chemin):
        with open(chemin) as f:
            tout = json.load(f)
    tout[etape] = infos
    with open(chemin, "w") as f:
        json.dump(tout, f, indent=2)


def masque_latent(m, marge=1):
    """Masque de pixels (B, 1, 128, 128), 1 = effacé -> masque de cases (B, 32, 32) booléen.

    Une case est « inconnue » si au moins un de ses 4x4 pixels est effacé. `marge` l'élargit encore
    de quelques cases : l'encodeur voit un peu autour de chaque case, donc les codes collés au trou
    sont abîmés par le trou et doivent eux aussi être redessinés.
    """
    ml = F.max_pool2d(m.float(), FACTEUR)
    if marge > 0:
        ml = F.max_pool2d(ml, 2 * marge + 1, stride=1, padding=marge)
    return ml[:, 0] > 0.5


def huit_variantes(X):
    """Les 8 symétries du carré (4 rotations x avec/sans miroir) d'images uint8 (N, H, W, 3)."""
    variantes = []
    for miroir in (False, True):
        base = X[:, :, ::-1] if miroir else X
        for k in range(4):
            variantes.append(np.rot90(base, k, axes=(1, 2)))
    return np.ascontiguousarray(np.concatenate(variantes))


@torch.no_grad()
def encoder_images(vq, X, device, batch=128):
    """Images uint8 (N, H, W, 3) -> codes (N, 32, 32) int64 sur `device`."""
    vq.eval()
    codes = []
    for i in range(0, len(X), batch):
        img = torch.stack([vers_tenseur(x) for x in X[i:i + batch]]).to(device)
        codes.append(vq.encoder(img))
    return torch.cat(codes)


# ============================================================================ Étape 1 : VQ-VAE

@torch.no_grad()
def evaluer_vqvae(vq, X_val, device, batch=64):
    """PSNR (image entière) et SSIM moyens de la reconstruction sans trou : le « plafond » de qualité."""
    vq.eval()
    psnrs, ssims, plein = [], [], np.ones(X_val.shape[1:3], np.uint8)
    for i in range(0, len(X_val), batch):
        img = torch.stack([vers_tenseur(x) for x in X_val[i:i + batch]]).to(device)
        rec = vers_uint8(vq.decoder(vq.encoder(img)))
        for o, r in zip(X_val[i:i + batch], rec):
            psnrs.append(psnr_trou(o, r, plein))
            ssims.append(ssim_img(o, r))
    vq.train()
    return float(np.mean(psnrs)), float(np.mean(ssims))


def entrainer_vqvae(chemin_config, chemin_npz, dossier=None, epochs=None, max_iters=None, device=None):
    cfg, dossier, device, noms = _preparer(chemin_config, dossier, device)
    p = cfg["vqvae"]
    epochs = epochs or p["epochs"]

    X_train = np.load(chemin_npz)["train"]
    X_val = np.load(chemin_npz)["val"]
    # Pas de trou pour le VQ-VAE : il apprend seulement à résumer puis redessiner des images entières.
    train = ZelligeDataset(chemin_npz, "train", masques=np.zeros(X_train.shape[:3], np.uint8), augmenter=True)
    loader = DataLoader(train, batch_size=p["batch"], shuffle=True, drop_last=True,
                        num_workers=cfg["donnees"]["num_workers"], pin_memory=(device == "cuda"))

    vq = creer_vqvae(p).to(device)
    print(f"VQ-VAE : {compter_parametres(vq)/1e6:.2f} M paramètres | dictionnaire {p['taille_dictionnaire']} codes")
    opt = torch.optim.Adam(vq.parameters(), lr=p["lr"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    historique, iters, t0 = [], 0, time.time()
    meilleur = {"psnr_val": -np.inf, "epoch": None, "ssim_val": None}
    for epoch in range(1, epochs + 1):
        s_rec = s_eng = 0.0
        n = 0
        for img, _, _ in loader:
            img = img.to(device)
            rec, _, eng = vq(img)
            perte_rec = F.mse_loss(rec, img)
            perte = perte_rec + p["beta_engagement"] * eng
            opt.zero_grad(set_to_none=True)
            perte.backward()
            opt.step()
            s_rec += perte_rec.item()
            s_eng += eng.item()
            n += 1
            iters += 1
            if max_iters and iters >= max_iters:
                break

        utilises = vq.quantificateur.codes_utilises()
        relances = vq.quantificateur.relancer_codes_morts()
        ligne = {"epoch": epoch, "perte_rec": s_rec / max(n, 1), "engagement": s_eng / max(n, 1),
                 "codes_utilises": utilises, "codes_relances": relances,
                 "psnr_val": np.nan, "ssim_val": np.nan, "minutes": (time.time() - t0) / 60}
        fin = epoch == epochs or (max_iters and iters >= max_iters)
        if epoch % p["tous_les"] == 0 or fin:
            psnr_v, ssim_v = evaluer_vqvae(vq, X_val, device)
            ligne.update(psnr_val=psnr_v, ssim_val=ssim_v)
            if psnr_v > meilleur["psnr_val"]:
                meilleur = {"psnr_val": psnr_v, "epoch": epoch, "ssim_val": ssim_v}
                torch.save({"vqvae": vq.state_dict(), "config": cfg, "epoch": epoch,
                            "psnr_val": psnr_v, "ssim_val": ssim_v}, os.path.join(dossier, noms["vqvae"]))
            print(f"[VQ-VAE epoch {epoch:3d}] MSE {ligne['perte_rec']:.4f} | engagement {ligne['engagement']:.4f} "
                  f"| codes utilisés {utilises}/{vq.K} (relancés {relances}) "
                  f"| val PSNR {psnr_v:.2f} dB SSIM {ssim_v:.3f}")
        historique.append(ligne)
        pd.DataFrame(historique).to_csv(os.path.join(dossier, noms["historique_vqvae"]), index=False)
        if fin:
            break

    pic = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0
    infos = {"pic_memoire_gpu_Go": round(pic, 3), "limite_Go": 12, "respecte_limite": pic <= 12,
             "device": device, "minutes": round((time.time() - t0) / 60, 2),
             "parametres_M": round(compter_parametres(vq) / 1e6, 2), "meilleur_epoch": meilleur["epoch"],
             "meilleur_psnr_val": meilleur["psnr_val"], "meilleur_ssim_val": meilleur["ssim_val"]}
    _noter_memoire(os.path.join(dossier, noms["memoire"]), "vqvae", infos)
    print(f"Pic mémoire GPU : {pic:.2f} Go (limite 12 Go) | durée {infos['minutes']} min")
    return pd.DataFrame(historique), infos


def charger_vqvae(chemin_pt, device="cpu"):
    ckpt = torch.load(chemin_pt, map_location=device, weights_only=False)
    vq = creer_vqvae(ckpt["config"]["vqvae"]).to(device)
    vq.load_state_dict(ckpt["vqvae"])
    vq.eval()
    return vq, ckpt


# ============================================================================ Étape 2 : PixelCNN

def banque_masques(n, graine, H=128, marge=1):
    """`n` masques d'entraînement (type et taille 5-45 % au hasard), déjà passés en cases 32x32."""
    rng = np.random.default_rng(graine)
    m = torch.from_numpy(np.stack([masque_aleatoire(rng, H) for _ in range(n)])).unsqueeze(1)
    return masque_latent(m, marge)


def perte_trou(pcnn, codes, ml, amp):
    """Entropie croisée moyenne sur les cases du trou."""
    connus = codes.masked_fill(ml, pcnn.K)                         # le trou devient « inconnu »
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        logits = pcnn(codes, connus, ml)
    pertes = F.cross_entropy(logits.float(), codes, reduction="none")
    return pertes[ml].mean()


def entrainer_pixelcnn(chemin_config, chemin_npz, dossier=None, epochs=None, max_iters=None, device=None):
    cfg, dossier, device, noms = _preparer(chemin_config, dossier, device)
    p, ev = cfg["pixelcnn"], cfg["evaluation"]
    epochs = epochs or p["epochs"]
    amp = bool(p.get("amp", True)) and device == "cuda"
    marge = p["marge_latente"]

    # --- Codes des images (calculés une seule fois par le VQ-VAE déjà entraîné)
    vq, _ = charger_vqvae(os.path.join(dossier, noms["vqvae"]), device)
    donnees = np.load(chemin_npz)
    codes_train = encoder_images(vq, huit_variantes(donnees["train"]), device)   # 697 x 8 grilles
    codes_val = encoder_images(vq, donnees["val"], device)
    print(f"Codes : train {tuple(codes_train.shape)} (8 symétries par image) | val {tuple(codes_val.shape)}")

    # --- Masques : banque aléatoire pour l'entraînement, masque fixe pour la validation
    banque = banque_masques(p["taille_banque_masques"], cfg["graine"], marge=marge).to(device)
    rng = np.random.default_rng(cfg["graine"])
    H = cfg["donnees"]["taille"]
    m_val = np.stack([creer_masque(ev["masque_type"], ev["masque_ratio"], rng, H) for _ in range(len(codes_val))])
    ml_val = masque_latent(torch.from_numpy(m_val).unsqueeze(1), marge).to(device)

    pcnn = creer_pixelcnn(p, vq.K).to(device)
    print(f"PixelCNN : {compter_parametres(pcnn)/1e6:.2f} M paramètres | AMP {amp}")
    opt = torch.optim.Adam(pcnn.parameters(), lr=p["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    historique, iters, t0 = [], 0, time.time()
    meilleur = {"perte_val": np.inf, "epoch": None}
    N, B = len(codes_train), p["batch"]
    for epoch in range(1, epochs + 1):
        pcnn.train()
        ordre = torch.randperm(N, device=device)
        somme, n = 0.0, 0
        for i in range(0, N - B + 1, B):
            codes = codes_train[ordre[i:i + B]]
            ml = banque[torch.randint(0, len(banque), (B,), device=device)]
            perte = perte_trou(pcnn, codes, ml, amp)
            opt.zero_grad(set_to_none=True)
            scaler.scale(perte).backward()
            scaler.step(opt)
            scaler.update()
            somme += perte.item()
            n += 1
            iters += 1
            if max_iters and iters >= max_iters:
                break

        ligne = {"epoch": epoch, "perte": somme / max(n, 1), "perte_val": np.nan,
                 "minutes": (time.time() - t0) / 60}
        fin = epoch == epochs or (max_iters and iters >= max_iters)
        if epoch % p["tous_les"] == 0 or fin:
            pcnn.eval()
            with torch.no_grad():
                pv = float(np.mean([perte_trou(pcnn, codes_val[j:j + B], ml_val[j:j + B], amp).item()
                                    for j in range(0, len(codes_val), B)]))
            ligne["perte_val"] = pv
            if pv < meilleur["perte_val"]:
                meilleur = {"perte_val": pv, "epoch": epoch}
                torch.save({"pixelcnn": pcnn.state_dict(), "config": cfg, "K": vq.K, "epoch": epoch,
                            "perte_val": pv}, os.path.join(dossier, noms["pixelcnn"]))
            print(f"[PixelCNN epoch {epoch:3d}] perte {ligne['perte']:.3f} | val {pv:.3f} "
                  f"| {ligne['minutes']:.1f} min")
        historique.append(ligne)
        pd.DataFrame(historique).to_csv(os.path.join(dossier, noms["historique_pixelcnn"]), index=False)
        if fin:
            break

    pic = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0
    infos = {"pic_memoire_gpu_Go": round(pic, 3), "limite_Go": 12, "respecte_limite": pic <= 12,
             "device": device, "minutes": round((time.time() - t0) / 60, 2),
             "parametres_M": round(compter_parametres(pcnn) / 1e6, 2), "amp": amp,
             "meilleur_epoch": meilleur["epoch"], "meilleure_perte_val": meilleur["perte_val"]}
    _noter_memoire(os.path.join(dossier, noms["memoire"]), "pixelcnn", infos)
    print(f"Pic mémoire GPU : {pic:.2f} Go (limite 12 Go) | durée {infos['minutes']} min")
    return pd.DataFrame(historique), infos


def charger_modeles(dossier, experience, device="cpu"):
    """Recharge le VQ-VAE et le PixelCNN d'une expérience. Renvoie (vq, pcnn, cfg)."""
    noms = noms_fichiers(experience)
    vq, ckpt_vq = charger_vqvae(os.path.join(dossier, noms["vqvae"]), device)
    ckpt = torch.load(os.path.join(dossier, noms["pixelcnn"]), map_location=device, weights_only=False)
    pcnn = creer_pixelcnn(ckpt["config"]["pixelcnn"], ckpt["K"]).to(device)
    pcnn.load_state_dict(ckpt["pixelcnn"])
    pcnn.eval()
    return vq, pcnn, ckpt["config"]


# ============================================================================ Complétion

@torch.no_grad()
def echantillonner(pcnn, codes_connus, ml, generateur, temperature=1.0, amp=False, rapide=False):
    """Tire les codes du trou un par un, dans l'ordre de lecture. Les codes hors du trou ne changent pas.

    rapide=False (v1, résultats d'origine) : à chaque case, le réseau calcule TOUTES les images du lot.
    rapide=True  (04b) : seulement les images dont le trou contient cette case. Mêmes probabilités,
                 donc mêmes résultats en moyenne, mais les tirages au sort ne sont pas les mêmes numéro par numéro.
    """
    codes = codes_connus.masked_fill(ml, 0)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        c = pcnn.contexte(codes_connus.masked_fill(ml, pcnn.K), ml)
    for i, j in ml.any(0).nonzero().tolist():                     # cases du trou, ligne par ligne
        concernees = ml[:, i, j]
        idx = concernees.nonzero().squeeze(1) if rapide else slice(None)
        # Le réseau est causal : la case (i, j) ne dépend que des lignes 0..i -> on ne calcule que celles-là.
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = pcnn.logits(codes[idx, :i + 1], c[idx, :, :i + 1])[:, :, i, j]
        probas = torch.softmax(logits.float() / temperature, dim=1)
        tirage = torch.multinomial(probas, 1, generator=generateur).squeeze(1)
        if rapide:
            codes[idx, i, j] = tirage
        else:
            codes[concernees, i, j] = tirage[concernees]
    return codes


def preremplir(X, masques, methode="telea"):
    """Remplit grossièrement le trou avant l'encodage, pour que les codes voisins du trou soient moins abîmés."""
    if methode == "telea":
        return np.stack([cv2.inpaint(x, m, 3, cv2.INPAINT_TELEA) for x, m in zip(X, masques)])
    Y = X.copy()
    Y[np.asarray(masques) == 1] = 127                              # gris moyen, comme l'image trouée du GAN
    return Y


@torch.no_grad()
def completer(vq, pcnn, X, masques, graine=0, n_propositions=1, batch=64, device="cpu",
              temperature=1.0, marge=1, preremplissage="telea", rapide=False):
    """Complète des images uint8 (N, H, W, 3) avec des masques (N, H, W), 1 = trou.

    Renvoie un tableau uint8 (n_propositions, N, H, W, 3) : n_propositions complétions différentes par image.
    Même `graine` -> mêmes propositions. `rapide` : voir `echantillonner` (False = comportement v1).
    """
    vq.eval()
    pcnn.eval()
    amp = device == "cuda"
    masques = np.asarray(masques).astype(np.uint8)
    resultats = []
    for i in range(0, len(X), batch):
        x, m = X[i:i + batch], masques[i:i + batch]
        n = len(x)
        img = torch.stack([vers_tenseur(a) for a in x]).to(device)
        mt = torch.from_numpy(m).float().unsqueeze(1).to(device)
        pre = torch.stack([vers_tenseur(a) for a in preremplir(x, m, preremplissage)]).to(device)

        codes = vq.encoder(pre).repeat(n_propositions, 1, 1)       # chaque image répétée n_propositions fois
        ml = masque_latent(mt, marge).repeat(n_propositions, 1, 1)
        gen = torch.Generator(device=device).manual_seed(graine + i)
        codes = echantillonner(pcnn, codes, ml, gen, temperature, amp, rapide)

        dec = vq.decoder(codes).clamp(-1, 1)
        img_r, mt_r = img.repeat(n_propositions, 1, 1, 1), mt.repeat(n_propositions, 1, 1, 1)
        finale = img_r * (1 - mt_r) + dec * mt_r                   # pixels connus d'origine + résultat dans le trou
        resultats.append(vers_uint8(finale).reshape(n_propositions, n, *X.shape[1:]))
    return np.concatenate(resultats, axis=1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--config", default="configs/vqvae_pixelcnn.yaml")
    a.add_argument("--npz", required=True)
    a.add_argument("--dossier", default=None)
    a.add_argument("--max_iters", type=int, default=None)
    args = a.parse_args()
    entrainer_vqvae(args.config, args.npz, args.dossier, max_iters=args.max_iters)
    entrainer_pixelcnn(args.config, args.npz, args.dossier, max_iters=args.max_iters)
