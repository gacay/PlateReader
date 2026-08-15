# Fonts in this folder

## LicensePlateUSA.ttf
- Font: "License Plate USA" by SpideRaYsfoNtS (dafont.com).
- License: Shareware. The free version is used here only to render our own
  synthetic evaluation plates. A separate commercial/embeddable version is sold
  by the author.
- Used by `src/generate_plates.py` (evaluation plate generation) only.

If this repository is made public, do not redistribute this .ttf. Either
gitignore it (see below) or replace it with an SIL OFL font such as Overpass.

To keep the font local instead of committing it, add to .gitignore:
    assets/fonts/*.ttf
