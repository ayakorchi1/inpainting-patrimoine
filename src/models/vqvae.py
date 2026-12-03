"""VQ-VAE : compresse une image 128x128 en une grille 32x32 de « codes » (numéros de 0 à K-1).

Encodeur      image (3, 128, 128) -> vecteurs (D, 32, 32)       (2 réductions de taille par 2)
Quantificateur chaque vecteur est remplacé par le plus proche des K vecteurs du dictionnaire
               -> une grille 32x32 de numéros, comme une mosaïque de K tesselles possibles
Décodeur      codes (D, 32, 32) -> image (3, 128, 128)

Le dictionnaire est mis à jour par moyennes mobiles (EMA) : chaque code se rapproche de la moyenne
des vecteurs qui l'ont choisi. C'est plus stable qu'une mise à jour par gradient.
Les codes jamais utilisés (« codes morts ») sont relancés sur des vecteurs de l'encodeur pris au hasard.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BlocResiduel(nn.Module):
    """sortie = entrée + correction (laisse passer l'information sans l'abîmer)."""

    def __init__(self, c, c_res):
        super().__init__()
        self.bloc = nn.Sequential(
            nn.ReLU(), nn.Conv2d(c, c_res, 3, 1, 1),
            nn.ReLU(), nn.Conv2d(c_res, c, 1),
        )

    def forward(self, x):
        return x + self.bloc(x)


class Encodeur(nn.Module):
    """128x128 -> 64x64 -> 32x32, puis D canaux par case."""

    def __init__(self, c, c_res, n_res, d):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Conv2d(3, c // 2, 4, 2, 1), nn.ReLU(),              # 64x64
            nn.Conv2d(c // 2, c, 4, 2, 1), nn.ReLU(),              # 32x32
            nn.Conv2d(c, c, 3, 1, 1),
            *[BlocResiduel(c, c_res) for _ in range(n_res)],
            nn.ReLU(), nn.Conv2d(c, d, 1),
        )

    def forward(self, x):
        return self.reseau(x)


class Decodeur(nn.Module):
    """32x32 (D canaux) -> 64x64 -> 128x128 (RGB)."""

    def __init__(self, c, c_res, n_res, d):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Conv2d(d, c, 3, 1, 1),
            *[BlocResiduel(c, c_res) for _ in range(n_res)],
            nn.ReLU(),
            nn.ConvTranspose2d(c, c // 2, 4, 2, 1), nn.ReLU(),     # 64x64
            nn.ConvTranspose2d(c // 2, 3, 4, 2, 1),                # 128x128
        )

    def forward(self, z):
        return self.reseau(z)


class Quantificateur(nn.Module):
    """Remplace chaque vecteur par le code le plus proche du dictionnaire (K codes de dimension D)."""

    def __init__(self, K, D, decroissance=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D, self.decroissance, self.eps = K, D, decroissance, eps
        self.register_buffer("dictionnaire", torch.randn(K, D))
        self.register_buffer("taille_ema", torch.zeros(K))
        self.register_buffer("somme_ema", torch.zeros(K, D))
        self.register_buffer("initialise", torch.tensor(False))
        self.derniers_vecteurs = None                              # pour relancer les codes morts

    def _a_plat(self, z):
        return z.permute(0, 2, 3, 1).reshape(-1, self.D)

    def indices(self, z):
        """Vecteurs (B, D, H, W) -> numéros des codes les plus proches (B, H, W)."""
        B, _, H, W = z.shape
        v = self._a_plat(z)
        dist = (v.pow(2).sum(1, keepdim=True) - 2 * v @ self.dictionnaire.t()
                + self.dictionnaire.pow(2).sum(1))
        return dist.argmin(1).view(B, H, W)

    def depuis_indices(self, idx):
        """Numéros (B, H, W) -> vecteurs du dictionnaire (B, D, H, W)."""
        return F.embedding(idx, self.dictionnaire).permute(0, 3, 1, 2).contiguous()

    def forward(self, z):
        v = self._a_plat(z)
        if self.training and not bool(self.initialise):
            # Départ : codes = vecteurs de l'encodeur pris au hasard (évite des codes jamais choisis)
            choix = torch.randint(0, v.shape[0], (self.K,), device=v.device)
            self.dictionnaire.copy_(v[choix].detach())
            self.somme_ema.copy_(self.dictionnaire)
            self.taille_ema.fill_(1.0)
            self.initialise.fill_(True)

        idx = self.indices(z)
        zq = self.depuis_indices(idx)

        if self.training:
            with torch.no_grad():
                un_parmi_k = F.one_hot(idx.view(-1), self.K).type(v.dtype)
                d = self.decroissance
                self.taille_ema.mul_(d).add_(un_parmi_k.sum(0), alpha=1 - d)
                self.somme_ema.mul_(d).add_(un_parmi_k.t() @ v.detach(), alpha=1 - d)
                n = self.taille_ema.sum()
                taille = (self.taille_ema + self.eps) / (n + self.K * self.eps) * n
                self.dictionnaire.copy_(self.somme_ema / taille.unsqueeze(1))
                self.derniers_vecteurs = v.detach()[torch.randperm(v.shape[0], device=v.device)[:4096]]

        perte_engagement = F.mse_loss(z, zq.detach())              # l'encodeur « s'engage » vers son code
        zq = z + (zq - z).detach()                                 # le gradient traverse la quantification
        return zq, idx, perte_engagement

    @torch.no_grad()
    def relancer_codes_morts(self, seuil=1.0):
        """Codes presque jamais choisis -> replacés sur des vecteurs récents de l'encodeur. Renvoie leur nombre."""
        if self.derniers_vecteurs is None:
            return 0
        morts = (self.taille_ema < seuil).nonzero().squeeze(1)
        if len(morts) == 0:
            return 0
        v = self.derniers_vecteurs
        nouveaux = v[torch.randint(0, v.shape[0], (len(morts),), device=v.device)]
        self.dictionnaire[morts] = nouveaux
        self.somme_ema[morts] = nouveaux
        self.taille_ema[morts] = 1.0
        return int(len(morts))

    def codes_utilises(self, seuil=1.0):
        return int((self.taille_ema >= seuil).sum())


class VQVAE(nn.Module):
    def __init__(self, canaux=128, canaux_residuels=64, blocs_residuels=2,
                 taille_dictionnaire=512, dim_code=64, decroissance_ema=0.99):
        super().__init__()
        self.encodeur = Encodeur(canaux, canaux_residuels, blocs_residuels, dim_code)
        self.quantificateur = Quantificateur(taille_dictionnaire, dim_code, decroissance_ema)
        self.decodeur = Decodeur(canaux, canaux_residuels, blocs_residuels, dim_code)

    @property
    def K(self):
        return self.quantificateur.K

    def forward(self, x):
        """Renvoie (reconstruction, codes (B, 32, 32), perte d'engagement)."""
        zq, idx, perte_engagement = self.quantificateur(self.encodeur(x))
        return self.decodeur(zq), idx, perte_engagement

    @torch.no_grad()
    def encoder(self, x):
        """Images (B, 3, 128, 128) dans [-1, 1] -> codes (B, 32, 32)."""
        return self.quantificateur.indices(self.encodeur(x))

    @torch.no_grad()
    def decoder(self, idx):
        """Codes (B, 32, 32) -> images (B, 3, 128, 128)."""
        return self.decodeur(self.quantificateur.depuis_indices(idx))


def creer_vqvae(cfg):
    """Construit le VQ-VAE à partir de la section `vqvae` d'une config."""
    return VQVAE(cfg["canaux"], cfg["canaux_residuels"], cfg["blocs_residuels"],
                 cfg["taille_dictionnaire"], cfg["dim_code"], cfg["decroissance_ema"])
