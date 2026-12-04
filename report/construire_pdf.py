"""Ancienne version simple : construit report/rapport_simple.pdf à partir de report/rapport.md
(le rapport officiel est report/rapport.tex -> report/rapport.pdf, compilé avec LaTeX) (Markdown -> HTML -> PDF avec Chrome ou Edge sans fenêtre).

Utilisation : python report/construire_pdf.py
Besoin : le paquet Python `markdown` et Google Chrome ou Microsoft Edge installés.
"""
import os
import re
import shutil
import subprocess
import tempfile

import markdown

ICI = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(ICI, "rapport.md")
PDF = os.path.join(ICI, "rapport_simple.pdf")
NAVIGATEURS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
               r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
               shutil.which("chrome") or "", shutil.which("chromium") or "", shutil.which("google-chrome") or ""]

CSS = """
@page { size: A4; margin: 17mm 17mm 16mm 17mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.3pt; line-height: 1.42; color: #1d1712; }
h1.titre { font-size: 19pt; margin: 0 0 2mm; color: #1f6b52; line-height: 1.15; }
p.soustitre { font-size: 11pt; color: #555; margin: 0 0 3mm; }
p.auteur { font-size: 9.5pt; color: #555; margin: 0 0 5mm; border-bottom: 2px solid #1f6b52; padding-bottom: 3mm; }
h1 { font-size: 13.5pt; color: #1f6b52; margin: 5mm 0 1.5mm; break-after: avoid; }
h2 { font-size: 11.3pt; color: #1d4e89; margin: 3.5mm 0 1mm; break-after: avoid; }
p, li { margin: 0 0 1.6mm; text-align: justify; }
ul, ol { margin: 0 0 2mm; padding-left: 6mm; }
table { border-collapse: collapse; margin: 2mm auto 3mm; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #cfc6b8; padding: 1.2mm 2.2mm; text-align: center; }
th { background: #f3efe8; }
td:first-child, th:first-child { text-align: left; }
figure { margin: 2.5mm 0 3mm; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 82mm; }
figcaption { font-size: 8.6pt; color: #555; margin-top: 1mm; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3efe8; padding: 0 1mm; }
em { color: #333; }
"""


def construire_html():
    texte = open(SOURCE, encoding="utf-8").read()
    entete = re.match(r"^---\n(.*?)\n---\n", texte, re.S)
    meta = dict(re.findall(r'^(\w+):\s*"(.*)"$', entete.group(1), re.M)) if entete else {}
    texte = texte[entete.end():] if entete else texte
    texte = re.sub(r"<!--.*?-->", "", texte, flags=re.S)                 # repères internes retirés
    # Une image seule sur sa ligne devient une figure numérotée avec sa légende
    numero = iter(range(1, 100))
    texte = re.sub(r"^!\[(.*?)\]\((.*?)\)\s*$",
                   lambda m: f'<figure><img src="{m.group(2)}"><figcaption>Figure {next(numero)} — {m.group(1)}'
                             f"</figcaption></figure>", texte, flags=re.M)
    corps = markdown.markdown(texte, extensions=["tables", "sane_lists"])
    tete = (f'<h1 class="titre">{meta.get("title", "")}</h1><p class="soustitre">{meta.get("subtitle", "")}</p>'
            f'<p class="auteur">Projet étudiant — dépôt <code>ayakorchi1/inpainting-patrimoine</code></p>')
    return f'<!doctype html><html lang="fr"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{tete}{corps}</body></html>'


def main():
    html = os.path.join(ICI, "_rapport.html")                             # dans report/ : les chemins ../results/ marchent
    open(html, "w", encoding="utf-8").write(construire_html())
    navigateur = next((n for n in NAVIGATEURS if n and os.path.exists(n)), None)
    if navigateur is None:
        raise SystemExit("Chrome ou Edge introuvable : ouvrir report/_rapport.html et l'imprimer en PDF à la main.")
    with tempfile.TemporaryDirectory() as profil:
        subprocess.run([navigateur, "--headless=new", "--disable-gpu", f"--user-data-dir={profil}",
                        "--allow-file-access-from-files", "--no-pdf-header-footer",
                        f"--print-to-pdf={PDF}", "file:///" + html.replace("\\", "/")],
                       check=True, capture_output=True, timeout=180)
    os.remove(html)
    print("PDF écrit :", PDF)


if __name__ == "__main__":
    main()
