"""PixelCNN conditionnel (version « gated », sans angle mort) sur la grille 32x32 de codes du VQ-VAE.

Idée : on remplit les codes manquants **un par un**, dans l'ordre de lecture (ligne par ligne, de gauche à droite).
Pour chaque case, le réseau donne une probabilité pour chacun des K codes, et on **tire au hasard** selon
ces probabilités. Deux tirages différents -> deux complétions différentes : la diversité fait partie de la méthode.

Le réseau a deux sources d'information :
1. Partie **causale** (couches « gated ») : les codes déjà placés **avant** la case courante (au-dessus et à gauche).
   Des convolutions masquées garantissent qu'il ne voit jamais la case courante ni les suivantes.
2. Partie **contexte** (non causale) : tous les codes **connus** de l'image (hors du trou), y compris ceux
   en dessous et à droite du trou. Les cases du trou y sont remplacées par un code spécial « inconnu » (numéro K).
   Sans elle, un PixelCNN classique ignorerait tout ce qui se trouve après la case courante.

Référence : van den Oord et al., « Conditional Image Generation with PixelCNN Decoders », 2016.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def porte(x):
    """Activation « gated » : tanh(a) * sigmoïde(b). La sigmoïde décide quelle part de l'information passe."""
    a, b = x.chunk(2, dim=1)
    return torch.tanh(a) * torch.sigmoid(b)


class CoucheGatee(nn.Module):
    """Une couche du PixelCNN avec une pile verticale (lignes au-dessus) et une pile horizontale (à gauche).

    type_A=True pour la première couche : elle ne doit pas voir la case courante elle-même.
    """

    def __init__(self, c, noyau, type_A=False, residuel=True):
        super().__init__()
        self.k, self.type_A, self.residuel = noyau, type_A, residuel
        k2 = noyau // 2
        self.vert = nn.Conv2d(c, 2 * c, (k2 + 1, noyau), padding=(k2, k2))
        self.horiz = nn.Conv2d(c, 2 * c, (1, k2 + 1), padding=(0, k2))
        self.v_vers_h = nn.Conv2d(2 * c, 2 * c, 1)
        self.h_res = nn.Conv2d(c, c, 1)
        self.cond = nn.Conv2d(c, 2 * c, 1)                         # apport du contexte (codes connus)
        if type_A:
            mv = torch.ones_like(self.vert.weight)
            mv[:, :, -1] = 0                                       # pas la ligne courante
            mh = torch.ones_like(self.horiz.weight)
            mh[:, :, :, -1] = 0                                    # pas la case courante
            self.register_buffer("masque_v", mv)
            self.register_buffer("masque_h", mh)

    def forward(self, xv, xh, c):
        H, W = xv.shape[-2:]
        wv, wh = self.vert.weight, self.horiz.weight
        if self.type_A:
            wv, wh = wv * self.masque_v, wh * self.masque_h
        k2 = self.k // 2
        # Sortie de la ligne i = lignes i-k2 ... i (rognage des k2 dernières lignes) : uniquement au-dessus.
        hv = F.conv2d(xv, wv, self.vert.bias, padding=(k2, k2))[:, :, :H, :]
        # Sortie de la colonne j = colonnes j-k2 ... j : uniquement à gauche.
        hh = F.conv2d(xh, wh, self.horiz.bias, padding=(0, k2))[:, :, :, :W]
        cc = self.cond(c)
        sortie_v = porte(hv + cc)
        sortie_h = self.h_res(porte(self.v_vers_h(hv) + hh + cc))
        if self.residuel:
            sortie_h = sortie_h + xh
        return sortie_v, sortie_h


class BlocContexte(nn.Module):
    """Bloc résiduel dilaté (non causal) qui diffuse l'information des codes connus sur toute la grille."""

    def __init__(self, c, dilatation):
        super().__init__()
        self.bloc = nn.Sequential(
            nn.ReLU(), nn.Conv2d(c, c, 3, 1, padding=dilatation, dilation=dilatation),
            nn.ReLU(), nn.Conv2d(c, c, 1),
        )

    def forward(self, x):
        return x + self.bloc(x)


class PixelCNNConditionnel(nn.Module):
    def __init__(self, K, canaux=128, couches=12, noyau_premiere=7, noyau=3,
                 dilatations_contexte=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__()
        self.K = K
        c = canaux
        self.emb = nn.Embedding(K, c)                              # codes déjà placés
        self.emb_contexte = nn.Embedding(K + 1, c)                 # codes connus ; K = « inconnu »
        self.entree_contexte = nn.Conv2d(c + 1, c, 3, 1, 1)        # + 1 canal : le masque
        self.contexte_blocs = nn.Sequential(*[BlocContexte(c, d) for d in dilatations_contexte])
        self.couches = nn.ModuleList(
            [CoucheGatee(c, noyau_premiere, type_A=True, residuel=False)]
            + [CoucheGatee(c, noyau) for _ in range(couches - 1)])
        self.sortie = nn.Sequential(nn.ReLU(), nn.Conv2d(c, c, 1), nn.ReLU(), nn.Conv2d(c, K, 1))

    def contexte(self, codes_connus, masque_lat):
        """codes_connus (B, H, W) avec K dans le trou ; masque_lat (B, H, W) booléen -> (B, C, H, W)."""
        e = self.emb_contexte(codes_connus).permute(0, 3, 1, 2)
        x = torch.cat([e, masque_lat.unsqueeze(1).to(e.dtype)], 1)
        return self.contexte_blocs(self.entree_contexte(x))

    def logits(self, codes, c):
        """codes (B, H, W) + contexte (B, C, H, W) -> scores (B, K, H, W) pour chaque case."""
        x = self.emb(codes).permute(0, 3, 1, 2)
        xv, xh = x, x
        for couche in self.couches:
            xv, xh = couche(xv, xh, c)
        return self.sortie(xh)

    def forward(self, codes, codes_connus, masque_lat):
        return self.logits(codes, self.contexte(codes_connus, masque_lat))


def creer_pixelcnn(cfg, K):
    """Construit le PixelCNN à partir de la section `pixelcnn` d'une config ; K = taille du dictionnaire."""
    return PixelCNNConditionnel(K, cfg["canaux"], cfg["couches"], cfg["noyau_premiere"], cfg["noyau"],
                                tuple(cfg["dilatations_contexte"]))
