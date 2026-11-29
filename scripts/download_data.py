"""Télécharge Kvasir-SEG dans data/kvasir-seg (images/ et masks/).

Si le téléchargement automatique échoue (réseau, URL modifiée), le script
explique comment le faire à la main. Vérifier la licence sur la page officielle.
"""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"  # page officielle : https://datasets.simula.no/kvasir-seg/
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = DATA / "kvasir-seg"


def manual_help():
    print(
        "\nTéléchargement manuel :\n"
        "  1. Ouvrir https://datasets.simula.no/kvasir-seg/ et télécharger l'archive.\n"
        f"  2. Extraire de façon à obtenir {TARGET}/images/*.jpg et {TARGET}/masks/*.jpg\n"
        "  3. Relancer : python scripts/make_splits.py\n"
    )


def main():
    if (TARGET / "images").exists() and (TARGET / "masks").exists():
        print(f"Déjà présent : {TARGET}")
        return
    DATA.mkdir(exist_ok=True)
    zip_path = DATA / "kvasir-seg.zip"
    try:
        print(f"Téléchargement de {URL} ...")
        urllib.request.urlretrieve(URL, zip_path)
    except Exception as e:  # réseau, 404, etc.
        print(f"Échec du téléchargement automatique : {e}")
        manual_help()
        sys.exit(1)

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA)
    # L'archive officielle s'extrait dans un dossier "Kvasir-SEG"
    extracted = next((p for p in DATA.iterdir() if p.is_dir() and p.name.lower() == "kvasir-seg"), None)
    if extracted and extracted != TARGET:
        if TARGET.exists():
            shutil.rmtree(TARGET)
        extracted.rename(TARGET)
    ok = (TARGET / "images").exists() and (TARGET / "masks").exists()
    print("OK" if ok else "Structure inattendue, vérifier le contenu de data/")
    if not ok:
        manual_help()


if __name__ == "__main__":
    main()
