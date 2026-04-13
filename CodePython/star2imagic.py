"""
=============================================================================
star2imagic.py — Convertisseur RELION STAR -> IMAGIC (.hed / .img)
=============================================================================
Reference : Orlov & Klaholz, AIMS Biophysics 13(1):111-130 (2026)
Auteur    : Cheriet Abdelmalek — M1 Stats UFR Strasbourg / Stage IGBMC

ROLE DE CE FICHIER
------------------
Convertit un fichier RELION .star en fichier IMAGIC (.hed + .img)
pour pouvoir l'utiliser comme entree dans le programme BKPR.

POURQUOI CE CONVERTISSEUR ?
BKPR (code d'Igor Orlov) lit les images au format IMAGIC.
Les logiciels modernes de cryo-EM (RELION, cryoSPARC) utilisent le
format STAR (Self-describing Text ARchive). Ce script fait le pont.

CORRESPONDANCE DES ANGLES :
    RELION AngleRot  (_rlnAngleRot)  = alpha IMAGIC (omega, rotation en plan)
    RELION AngleTilt (_rlnAngleTilt) = beta  IMAGIC (theta, tilt)
    RELION AnglePsi  (_rlnAnglePsi)  = gamma IMAGIC (phy, rotation en plan)

    Theoreme T6 : seuls beta et gamma determinent la direction de projection.
    AnglePsi/alpha n'intervient pas dans le calcul des poids de Voronoi.

FORMAT IMAGIC :
    .hed : fichier d'en-tetes — 1 en-tete de 1024 octets par image
           contient : dimensions, angles, statistiques, etc.
    .img : fichier de pixels — N * img_size * img_size floats 32-bit

UTILISATION :
    python star2imagic.py <input.star> [output_base] [image_size]
    Ex : python star2imagic.py subset.star run_ct24 128
"""

import struct    # pack/unpack : ecriture binaire des en-tetes et pixels
import sys       # argv : arguments de la ligne de commande
import math      # sin, cos : generation des images synthetiques


# =============================================================================
# Lecture du fichier STAR
# =============================================================================

def read_star_file(filename):
    """
    Lit un fichier RELION STAR et extrait les angles d'Euler de chaque image.
    Equivalent de la lecture dans ReadAllAnglesFromHED (BKPR), mais
    depuis le format STAR au lieu de IMAGIC.

    FORMAT STAR (extrait) :
        data_particles
        loop_
        _rlnAngleRot  #1       <- colonne 1
        _rlnAngleTilt #2       <- colonne 2
        _rlnAnglePsi  #3       <- colonne 3
        15.32  47.81  -23.10   <- donnees
        ...

    ALGORITHME :
    1. Chercher la section "data_particles"
    2. Parser les headers "loop_" pour trouver les indices des colonnes
    3. Lire les lignes de donnees et extraire rot, tilt, psi

    Entree  : filename (str) — chemin vers le fichier .star
    Sortie  : list of tuple (rot, tilt, psi) — angles en degres
    """
    angles = []   # liste des triplets (AngleRot, AngleTilt, AnglePsi)

    with open(filename, 'r') as f:
        content = f.read()   # lire tout le fichier en memoire

    # Verifier que la section data_particles existe
    if 'data_particles' not in content:
        print("[ERR] Section data_particles non trouvee dans le fichier .star")
        return angles   # retourner liste vide

    lines = content.split('\n')   # decouper en lignes

    in_particles = False    # True quand on est dans la section data_particles
    rot_idx  = None         # indice de la colonne AngleRot (0-based)
    tilt_idx = None         # indice de la colonne AngleTilt
    psi_idx  = None         # indice de la colonne AnglePsi

    for i, line in enumerate(lines):
        # --- Detection du debut de la section particles ---
        if 'data_particles' in line:
            in_particles = True
            continue

        if not in_particles:
            continue   # ignorer les lignes avant data_particles

        # --- Parsing des headers de colonnes ---
        # Les colonnes sont definies par des lignes commencant par "_rln..."
        if line.strip().startswith('_rlnAngleRot'):
            # Extraire le numero de colonne apres le '#'
            try:
                parts = line.split('#')
                if len(parts) > 1:
                    rot_idx = int(parts[1].strip()) - 1   # 0-based
            except (ValueError, IndexError):
                pass

        elif line.strip().startswith('_rlnAngleTilt'):
            try:
                parts = line.split('#')
                if len(parts) > 1:
                    tilt_idx = int(parts[1].strip()) - 1
            except (ValueError, IndexError):
                pass

        elif line.strip().startswith('_rlnAnglePsi'):
            try:
                parts = line.split('#')
                if len(parts) > 1:
                    psi_idx = int(parts[1].strip()) - 1
            except (ValueError, IndexError):
                pass

        # --- Lecture des lignes de donnees ---
        # Une ligne de donnees valide commence par un chiffre, '/' ou '@'
        # (chemins d'images RELION) et contient les angles
        if (in_particles and line.strip() and
                not line.startswith('_') and
                not line.startswith('loop_') and
                rot_idx is not None):

            if (line.startswith('@') or
                    (line.strip() and line.strip()[0].lstrip('-').replace('.', '').isdigit()) or
                    '/' in line):

                parts = line.split()   # decouper la ligne en colonnes

                # Verifier qu'on a suffisamment de colonnes
                max_idx = max([
                    idx for idx in [rot_idx, tilt_idx, psi_idx]
                    if idx is not None
                ])
                if len(parts) > max_idx:
                    try:
                        rot  = float(parts[rot_idx])     # AngleRot = alpha IMAGIC
                        tilt = float(parts[tilt_idx])    # AngleTilt = beta IMAGIC
                        psi  = float(parts[psi_idx]) if psi_idx is not None else 0.0
                        angles.append((rot, tilt, psi))
                    except (ValueError, IndexError):
                        continue   # ignorer les lignes mal formees

    return angles   # liste de (AngleRot, AngleTilt, AnglePsi) en degres


# =============================================================================
# Creation d'un en-tete IMAGIC
# =============================================================================

def create_imagic_header(image_index, width, height, num_images,
                         alpha=0.0, beta=0.0, gamma=0.0):
    """
    Cree un en-tete IMAGIC de 1024 octets pour une image.
    Equivalent de la structure ImageHeaderIMAGIC dans bkpr_imagic_io.py.

    STRUCTURE DE L'EN-TETE IMAGIC (256 mots de 4 octets = 1024 octets) :
    La structure complete est dans bkpr_imagic_io.py (ImageHeaderIMAGIC).
    Ici on ne remplit que les champs essentiels pour BKPR.

    CHAMPS IMPORTANTS POUR BKPR :
        ifol   (mot 2)  : nombre total d'images - 1 (dans la 1ere image)
        ixlp   (mot 13) : largeur de l'image (pixels)
        iylp   (mot 14) : hauteur de l'image (pixels)
        alpha  (mot 65) : angle alpha (omega) en degres
        beta   (mot 66) : angle beta (theta) en degres
        gamma  (mot 67) : angle gamma (phy) en degres

    CONVENTION D'INDEXATION IMAGIC :
    - La 1ere image (index 0) contient ifol = nombre_total - 1
    - Les images suivantes ont ifol = 0 (non significatif)
    - L'index commence a 1 dans le champ imn

    Entrees :
        image_index : int   — index de l'image (0-based)
        width       : int   — largeur en pixels
        height      : int   — hauteur en pixels
        num_images  : int   — nombre total d'images dans le fichier
        alpha,beta,gamma : float — angles d'Euler en degres

    Sortie  : bytes — en-tete de 1024 octets
    """

    # Initialiser le tableau de 256 flottants a zero
    header = [0.0] * 256   # 256 mots de 4 octets = 1024 octets

    # Champ imn (mot 1, index 0) : numero de l'image (1-based)
    header[0] = float(image_index + 1)

    # Champ ifol (mot 2, index 1) : nb total images - 1 (seulement dans image 0)
    header[1] = float(num_images - 1) if image_index == 0 else 0.0

    # Champ ixlp (mot 13, index 12) : largeur en pixels (nb de colonnes)
    header[12] = float(width)

    # Champ iylp (mot 14, index 13) : hauteur en pixels (nb de lignes)
    header[13] = float(height)

    # Champ npixel (mot 12, index 11) : nombre total de pixels par image
    header[11] = float(width * height)

    # Champs des angles d'Euler (mots 65, 66, 67 = indices 64, 65, 66)
    header[64] = alpha    # alpha (omega) : rotation dans le plan image
    header[65] = beta     # beta (theta)  : angle de tilt
    header[66] = gamma    # gamma (phy)   : rotation en plan

    # Convertir en bytes : 256 flottants 32-bit little-endian
    header_bytes = struct.pack('256f', *header)
    return header_bytes   # 1024 octets


# =============================================================================
# Generation d'une image synthetique
# =============================================================================

def create_synthetic_image(width, height, angle_rot, angle_tilt):
    """
    Genere une image 2D synthetique basee sur les angles de projection.

    POURQUOI ?
    Ce convertisseur cree des images synthetiques pour les tests.
    Les images reelles seraient lues depuis un fichier RELION .mrcs
    ou similaire. Les images synthetiques permettent de verifier que
    le pipeline BKPR fonctionne avec des angles extraits d'un fichier STAR.

    FORMULE :
        pixel(x, y) = 100 + 50 * sin((x + rot) / 50) * cos((y + tilt) / 50)
    Produit une image avec des variations douces dependant de l'orientation.

    Entrees :
        width, height : int   — dimensions de l'image en pixels
        angle_rot     : float — AngleRot en degres (influence la periodicite en x)
        angle_tilt    : float — AngleTilt en degres (influence la periodicite en y)

    Sortie  : list of float — pixels de l'image (row-major, float32)
    """
    image = []
    for y in range(height):          # parcours des lignes (axe vertical)
        for x in range(width):       # parcours des colonnes (axe horizontal)
            # Valeur basee sur la position et les angles
            val = (100.0
                   + 50.0 * math.sin((x + angle_rot) / 50.0)
                   * math.cos((y + angle_tilt) / 50.0))
            image.append(val)   # ajouter le pixel
    return image


# =============================================================================
# Conversion principale
# =============================================================================

def convert_star_to_imagic(star_file, imagic_base, image_size=128):
    """
    Convertit un fichier RELION STAR en fichier IMAGIC (.hed + .img).

    POURQUOI ?
    BKPR lit les images au format IMAGIC. Cette fonction cree les deux
    fichiers IMAGIC a partir des angles contenus dans le fichier STAR.

    PIPELINE :
        1. Lire le .star -> extraire N triplets (rot, tilt, psi)
        2. Ouvrir .hed (en-tetes) et .img (pixels) en ecriture binaire
        3. Pour chaque image i :
           a. Ecrire l'en-tete IMAGIC (1024 octets) dans .hed
           b. Ecrire les pixels de l'image (image_size^2 floats) dans .img
        4. Fermer les fichiers

    FORMAT BINAIRE DES PIXELS :
    Chaque pixel est un float 32-bit little-endian.
    Une image image_size x image_size occupe image_size^2 * 4 octets.

    Entrees :
        star_file   : str — chemin du fichier .star d'entree
        imagic_base : str — chemin de base de sortie (sans extension)
        image_size  : int — taille des images en pixels (carre)

    Sortie  : aucune
    Effet   : cree imagic_base.hed et imagic_base.img
    """
    print(f"[STAR] Lecture : {star_file}")
    angles = read_star_file(star_file)   # extraire les angles du .star
    n_images = len(angles)

    if n_images == 0:
        print("[ERR] Aucune particule trouvee dans le fichier STAR")
        return

    print(f"[STAR] {n_images} projections trouvees")
    print(f"[IMAGIC] Creation : {imagic_base}.hed + {imagic_base}.img")
    print(f"[IMG] Taille : {image_size} x {image_size} pixels")

    # Ouvrir les deux fichiers de sortie en ecriture binaire
    with (open(f"{imagic_base}.hed", "wb") as hed,   # en-tetes (1024 B/image)
          open(f"{imagic_base}.img", "wb") as img):  # pixels (float32)

        for idx, (rot, tilt, psi) in enumerate(angles):
            # Affichage de la progression (tous les 10%)
            step = max(1, n_images // 10)
            if idx % step == 0:
                print(f"  [{idx+1}/{n_images}] Conversion en cours...")

            # --- Ecrire l'en-tete IMAGIC ---
            # rot  = AngleRot  = alpha IMAGIC
            # tilt = AngleTilt = beta  IMAGIC
            # psi  = AnglePsi  = gamma IMAGIC
            hdr = create_imagic_header(
                idx, image_size, image_size, n_images,
                alpha=rot, beta=tilt, gamma=psi   # angles IMAGIC
            )
            hed.write(hdr)   # ecrire 1024 octets dans .hed

            # --- Ecrire les pixels de l'image synthetique ---
            pixels = create_synthetic_image(image_size, image_size, rot, tilt)
            # Convertir en binaire : n_pixels flottants 32-bit little-endian
            img_bytes = struct.pack(f'{len(pixels)}f', *pixels)
            img.write(img_bytes)   # ecrire image_size^2 * 4 octets dans .img

    # Afficher un resume des tailles de fichiers
    print("Conversion terminee")
    print(f"  {imagic_base}.hed : {n_images * 1024 / 1024:.1f} KB (en-tetes)")
    print(f"  {imagic_base}.img : "
          f"{n_images * image_size * image_size * 4 / 1024 / 1024:.1f} MB (pixels)")


# =============================================================================
# Point d'entree
# =============================================================================

if __name__ == "__main__":
    # --- Verifier les arguments de la ligne de commande ---
    if len(sys.argv) < 2:
        print("Usage : python3 star2imagic.py <input.star> [output_base] [size]")
        print("  Exemple : python3 star2imagic.py subset.star run_ct24 128")
        print()
        print("  input.star   : fichier RELION STAR avec _rlnAngleRot/Tilt/Psi")
        print("  output_base  : nom de base des fichiers IMAGIC de sortie")
        print("                 (default : meme nom que input sans extension)")
        print("  size         : taille des images en pixels (default : 128)")
        sys.exit(1)

    # Fichier STAR d'entree (obligatoire)
    star_file = sys.argv[1]

    # Fichier IMAGIC de sortie (defaut : meme nom sans extension)
    output_base = sys.argv[2] if len(sys.argv) > 2 else star_file.replace('.star', '')

    # Taille des images synthetiques (defaut : 128x128 pixels)
    image_size = int(sys.argv[3]) if len(sys.argv) > 3 else 128

    # Lancer la conversion
    convert_star_to_imagic(star_file, output_base, image_size)

# EOF
