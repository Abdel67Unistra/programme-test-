"""
=============================================================================
bkpr_analysis.py — Equivalent de BKPR_Analysis.cpp (C++ Igor M. Orlov)
=============================================================================
Reference : Orlov & Klaholz, AIMS Biophysics 13(1):111-130 (2026)
Auteur    : Cheriet Abdelmalek — M1 Stats UFR Strasbourg / Stage IGBMC

ROLE DE CE FICHIER
------------------
Ce fichier gere la configuration et l'allocation des ressources.
Il contient 4 fonctions dans le meme ordre que BKPR_Analysis.cpp :

  AnalyseConfig     : complete pcfg a partir du nom des fichiers d'entree
  GrabAllResources  : alloue memoire, ouvre fichiers
  ClearProgramConfig: ferme fichiers, libere ressources
  PrintProgramConfig: affiche la configuration sur stdout

PLACE DANS LE PIPELINE :
  main() -> AnalyseConfig() -> PrintProgramConfig()
         -> ComputeWeights() [optionnel]
         -> GrabAllResources()
         -> boucle images
         -> ClearProgramConfig()
"""

import math                         # pour les calculs de taille (sqrt)
import numpy as np                  # tableaux numpy pour mask, filter, image, map
from pathlib import Path            # gestion des chemins de fichiers
from bkpr_header import ProgramConfig  # structure de configuration
from bkpr_imagic_io import (
    GetNumberOfBoxesIMAGIC,         # compte les images dans un .hed
    GetBoxWidthIMAGIC,              # largeur des images
    GetBoxHeightIMAGIC,             # hauteur des images
    CheckAnglesInHeaderIMAGIC       # verifie si angles dans le header
)


# =============================================================================
# AnalyseConfig
# =============================================================================

def AnalyseConfig(pcfg):
    """
    Analyse la configuration et calcule toutes les dimensions derivees.
    Equivalent C++ AnalyseConfig dans BKPR_Analysis.cpp.

    POURQUOI ?
    L'utilisateur ne fournit que les noms de base des fichiers et la
    symetrie. Cette fonction calcule TOUT le reste : noms complets,
    dimensions de la boite de retroprojetion, parametres de symetrie.

    TAILLE DE LA BOITE (box_size) :
    La retroprojetion d'une carte de cote map_size necessite une image
    assez grande pour que la diagonale 3D tienne : diag = map_size*sqrt(3).
    On ajoute 16 pixels de marge et du padding :
        box_size_initial = int(map_size * 1.732) + 16   (sqrt(3) ≈ 1.732)
        pad_sx = (box_size_initial - img_sx) // 2 + 1
        pad_sy = (box_size_initial - img_sy) // 2 + 1
        box_size_final = map_size + pad_sx + pad_sx       (recalcule)

    SYMETRIES SUPPORTEES :
        C1 / N : asymetrique, 1 unite, carte complete
        Cn     : cyclique d'ordre n, n unites, carte complete
        Dn     : diedral d'ordre n, 2n unites, quart de carte
        T      : tetraedrique, 12 unites, quart de carte
        O      : octaedrique, 24 unites, quart de carte
        I      : icosaedrique, 60 unites, quart de carte

    Entree  : pcfg (ProgramConfig) — partiellement rempli par main()
    Sortie  : bool — True si succes, False si symetrie inconnue
    Effet   : remplit pcfg.img_hed_fname, box_size, n_asym_units, etc.
    """

    # --- Construction des noms de fichiers complets ---
    # Chaque fichier IMAGIC a deux composantes : .hed (en-tetes) et .img (pixels)
    base_img = Path(pcfg.img_fname).stem           # nom sans extension
    pcfg.img_hed_fname = f"{base_img}.hed"         # ex. "run_ct24_subset.hed"
    pcfg.img_img_fname = f"{base_img}.img"         # ex. "run_ct24_subset.img"

    base_map = Path(pcfg.map_fname).stem
    pcfg.map_hed_fname = f"{base_map}.hed"         # carte 3D en-tetes
    pcfg.map_img_fname = f"{base_map}.img"         # carte 3D pixels

    base_plt = Path(pcfg.plt_fname).stem
    pcfg.plt_dat_fname = f"{base_plt}.plt"         # fichier angles texte

    base_prj = Path(pcfg.prj_fname).stem
    pcfg.prj_hed_fname = f"{base_prj}.hed"         # reprojections en-tetes
    pcfg.prj_img_fname = f"{base_prj}.img"         # reprojections pixels

    pcfg.temp_hed_fname = f"{base_img}_tmp.hed"    # fichier temporaire

    # --- Lecture des dimensions depuis le fichier IMAGIC ---
    # GetNumberOfBoxesIMAGIC lit le champ ifol du 1er en-tete : ifol+1 = N images
    pcfg.n_img  = GetNumberOfBoxesIMAGIC(pcfg.img_hed_fname)
    # GetBoxWidthIMAGIC  lit le champ ixlp (nombre de colonnes)
    pcfg.img_sx = GetBoxWidthIMAGIC(pcfg.img_hed_fname)
    # GetBoxHeightIMAGIC lit le champ iylp (nombre de lignes)
    pcfg.img_sy = GetBoxHeightIMAGIC(pcfg.img_hed_fname)

    # --- Calcul des dimensions de la boite de retroprojetion ---
    # La carte 3D a le meme cote que la plus grande dimension de l'image
    pcfg.map_size = max(pcfg.img_sx, pcfg.img_sy)

    # La boite paddee doit contenir la diagonale 3D : diag = sqrt(3)*map_size
    # sqrt(3) ≈ 1.732 ; on ajoute 16 pixels de securite
    pcfg.box_size = int(pcfg.map_size * 1.732) + 16

    # Padding : nombre de pixels de zeros a ajouter sur chaque bord
    pcfg.pad_sx = (pcfg.box_size - pcfg.img_sx) // 2 + 1
    pcfg.pad_sy = (pcfg.box_size - pcfg.img_sy) // 2 + 1

    # Recalcul de box_size pour etre symetrique autour de l'image
    pcfg.box_size = pcfg.map_size + pcfg.pad_sx + pcfg.pad_sx

    # Taille en pixels
    pcfg.img_n_pixels = pcfg.img_sx * pcfg.img_sy          # pixels par image 2D
    pcfg.box_n_pixels = pcfg.box_size * pcfg.box_size      # pixels dans la boite
    pcfg.map_n_pixels = pcfg.map_size**3                    # voxels dans la carte 3D

    # --- Decodage de la symetrie moleculaire ---
    # sym_id : identifiant interne (code ASCII de la lettre)
    # n_asym_units : nombre d'operations de symetrie distinctes
    # map_part : 1=carte entiere, 4=seul 1/4 suffisant (symetries hautes)

    if pcfg.sym_name == "C1":
        # Pas de symetrie : 1 seule unite asymetrique, carte entiere
        pcfg.sym_id = ord('N')     # N pour None
        pcfg.n_asym_units = 1
        pcfg.map_part = 1

    elif pcfg.sym_name == "TETRAGONAL":
        # Symetrie tetraedrique T : 12 unites (4 axes C3 + 3 axes C2)
        pcfg.sym_id = ord('T')
        pcfg.n_asym_units = 12
        pcfg.map_part = 4          # quart de carte suffit par symetrie

    elif pcfg.sym_name == "CUBIC":
        # Symetrie octaedrique O : 24 unites (axes C4, C3, C2)
        pcfg.sym_id = ord('O')
        pcfg.n_asym_units = 24
        pcfg.map_part = 4

    elif pcfg.sym_name == "ICOSAHEDRAL":
        # Symetrie icosaedrique I : 60 unites (axes C5, C3, C2)
        # Utilisee pour les capsides virales (ex. bacteriophages)
        pcfg.sym_id = ord('I')
        pcfg.n_asym_units = 60
        pcfg.map_part = 4

    elif pcfg.sym_name[0] == 'C':
        # Symetrie cyclique Cn : n rotations autour de l'axe Z
        pcfg.sym_id = ord('C')
        try:
            n = int(pcfg.sym_name[1:])   # extraire le chiffre, ex. C5 -> 5
            pcfg.n_asym_units = n
            pcfg.map_part = 1
        except ValueError:
            return False    # format invalide

    elif pcfg.sym_name[0] == 'D':
        # Symetrie diedrale Dn : n rotations C2 perpendiculaires + Cn axial
        # Ordre = 2n
        pcfg.sym_id = ord('D')
        try:
            n = int(pcfg.sym_name[1:])   # ex. D6 -> 6
            pcfg.n_asym_units = n * 2    # 2n unites au total
            # quart de carte si n pair (symetrie supplementaire)
            pcfg.map_part = 4 if (n % 2 == 0) else 1
        except ValueError:
            return False

    else:
        # Symetrie inconnue
        pcfg.sym_id = ord('-')
        pcfg.n_asym_units = 0
        pcfg.map_part = 0
        return False   # erreur : AnalyseConfig retourne False

    # Nombre total de retroprojections = N images * n_asym_units symetries
    pcfg.full_n_img = pcfg.n_img * pcfg.n_asym_units

    # Pas encore de ponderation Voronoi (sera True si ComputeWeights reussit)
    pcfg.actual_weighing = False

    return True   # succes


# =============================================================================
# GrabAllResources
# =============================================================================

def GrabAllResources(pcfg):
    """
    Alloue tous les buffers memoire et ouvre les fichiers necessaires.
    Equivalent C++ GrabAllResources dans BKPR_Analysis.cpp.

    POURQUOI ?
    En C++, l'allocation memoire avec new[] est explicite. En Python,
    on utilise numpy pour les tableaux numeriques (plus efficace que
    les listes Python pour les calculs intensifs).

    BUFFERS ALLOUES :
    - mask   : array(box_size, box_size) float32
               1.0 dans la zone image, 0.0 en padding
               -> applique apres IFFT pour supprimer les artefacts de bord
    - filter : array(box_size, box_size) float64
               valeurs du filtre de Hamming (rempli par CreateFilter)
    - image  : array(box_size, box_size) complex64
               image courante : zeros -> pixels -> FFT -> filtre -> IFFT
    - map    : array(map_size^3,) float64
               carte 3D accumulee par retroprojetion
    - sym_matrices : liste de n_asym_units listes[9] float
               matrices de rotation de symetrie (remplies par ComputeSymmetry)

    FICHIERS OUVERTS :
    - img_hed, img_img : images d'entree en lecture
    - plt              : angles texte (si header_angles=False)
    - weights_file     : poids Voronoi (si weights.txt existe)
    - prj_hed, prj_img : reprojections en ecriture (si reprojections=True)

    Entree  : pcfg (ProgramConfig) — rempli par AnalyseConfig
    Sortie  : bool — True si succes, False si erreur d'ouverture de fichier
    Effet   : remplit pcfg.mask, filter, image, map, sym_matrices + fichiers
    """

    # Creer les fichiers de sortie (vides pour l'instant)
    Path(pcfg.map_hed_fname).touch()   # cree le .hed de la carte 3D
    Path(pcfg.map_img_fname).touch()   # cree le .img de la carte 3D

    # --- Masque circulaire ---
    # 1.0 dans la zone image (sans padding), 0.0 en dehors
    # Dimensions : box_size x box_size
    pcfg.mask = np.zeros((pcfg.box_size, pcfg.box_size), dtype=np.float32)
    for j in range(pcfg.box_size):                      # parcours des lignes
        for i in range(pcfg.box_size):                  # parcours des colonnes
            if (pcfg.pad_sx <= i < pcfg.box_size - pcfg.pad_sx and
                    pcfg.pad_sy <= j < pcfg.box_size - pcfg.pad_sy):
                pcfg.mask[j, i] = 1.0    # dans la zone image : valide

    # --- Filtre (initialise a 1, sera rempli par CreateFilter) ---
    pcfg.filter = np.ones((pcfg.box_size, pcfg.box_size), dtype=np.float64)

    # --- Buffer image complexe (zeros par defaut) ---
    # Complexe car la FFT produit des nombres complexes
    # CORRECTION BUG 2 : complex128 = fftw_complex (double[2]) comme en C++
    pcfg.image = np.zeros((pcfg.box_size, pcfg.box_size), dtype=np.complex128)

    # --- Carte 3D (zeros = accumulation commence a 0) ---
    # Stockee en 1D pour faciliter l'indexage dans la boucle de retroprojetion
    pcfg.map = np.zeros(pcfg.map_n_pixels, dtype=np.float64)

    # --- Buffer reprojection (si demandees) ---
    if pcfg.reprojections:
        # CORRECTION BUG 2 : complex128 comme en C++
        pcfg.reprojection = np.zeros(
            (pcfg.box_size, pcfg.box_size), dtype=np.complex128
        )
        Path(pcfg.temp_hed_fname).touch()   # fichier temporaire pour reprojections

    # --- Matrices de symetrie (initialisees a zeros, remplies par ComputeSymmetry) ---
    # Chaque matrice est une liste de 9 float (matrice 3x3 stockee ligne par ligne)
    pcfg.sym_matrices = [[0.0]*9 for _ in range(pcfg.n_asym_units)]

    # --- Ouverture des fichiers ---
    try:
        # Images d'entree (lecture binaire)
        pcfg.img_hed = open(pcfg.img_hed_fname, "rb")   # en-tetes
        pcfg.img_img = open(pcfg.img_img_fname, "rb")   # pixels

        # CORRECTION BUG 6 : detection automatique de l'endianness
        # C++ lit nativement (little-endian sur Linux x86)
        # Champ realtype a l'offset 68*4=272 octets dans l'en-tete IMAGIC
        # 33686018 (0x02020202) = little-endian
        # 67372036 (0x04040404) = big-endian
        import struct as _struct
        first_hdr = pcfg.img_hed.read(1024)
        pcfg.img_hed.seek(0)
        if len(first_hdr) >= 276:
            rt_le, = _struct.unpack_from('<i', first_hdr, 272)
            rt_be, = _struct.unpack_from('>i', first_hdr, 272)
            if rt_be in (33686018, 67372036, 16777216):
                pcfg.endianness = '>'
                print("Endianness detecte : big-endian")
            else:
                pcfg.endianness = '<'
        else:
            pcfg.endianness = '<'

        # Fichier angles texte (si utilise)
        if Path(pcfg.plt_dat_fname).exists():
            pcfg.plt = open(pcfg.plt_dat_fname, "r")

        # Fichier poids Voronoi (lecture si disponible)
        if Path(pcfg.weights_fname).exists():
            pcfg.weights_file = open(pcfg.weights_fname, "r")

        # Fichiers de reprojections (ecriture)
        if pcfg.reprojections:
            pcfg.prj_hed      = open(pcfg.prj_hed_fname, "wb")
            pcfg.prj_img      = open(pcfg.prj_img_fname, "wb")
            pcfg.temp_img_hed = open(pcfg.temp_hed_fname, "wb")

    except Exception as e:
        print(f"***ERROR*** ouverture fichiers : {e}")
        return False   # echec : un fichier est inaccessible

    return True   # succes : tout est ouvert et alloue


# =============================================================================
# ClearProgramConfig
# =============================================================================

def ClearProgramConfig(pcfg):
    """
    Ferme tous les fichiers ouverts et supprime les fichiers incomplets.
    Equivalent C++ ClearProgramConfig dans BKPR_Analysis.cpp.

    POURQUOI ?
    Si le programme se termine normalement ou par erreur, il faut :
    1. Fermer proprement tous les descripteurs de fichiers
    2. Supprimer les fichiers de sortie incomplets (si la reconstruction
       n'est pas terminee) pour eviter des fichiers corrompus

    CONVENTION :
    En C++, cette fonction retourne 0 (EXIT_SUCCESS) ou 1 (EXIT_FAILURE).
    Elle est appelee dans main() par : return ClearProgramConfig(pcfg).

    Entree  : pcfg (ProgramConfig)
    Sortie  : int — 0 toujours (pour return dans main)
    Effet   : ferme fichiers, supprime incomplets
    """

    # --- Fermeture des fichiers ouverts (None-safe) ---
    if pcfg.img_hed:      pcfg.img_hed.close()       # .hed images entree
    if pcfg.img_img:      pcfg.img_img.close()       # .img images entree
    if pcfg.plt:          pcfg.plt.close()           # .plt angles
    if pcfg.prj_hed:      pcfg.prj_hed.close()       # .hed reprojections
    if pcfg.prj_img:      pcfg.prj_img.close()       # .img reprojections
    if pcfg.weights_file: pcfg.weights_file.close()  # fichier poids
    if pcfg.temp_img_hed: pcfg.temp_img_hed.close()  # fichier temp

    # --- Suppression des fichiers de sortie incomplets ---
    if not pcfg.reconstruction_done:
        # La reconstruction n'est pas terminee : supprimer les fichiers partiels
        try:
            Path(pcfg.map_hed_fname).unlink(missing_ok=True)  # .hed carte 3D
            Path(pcfg.map_img_fname).unlink(missing_ok=True)  # .img carte 3D
        except Exception:
            pass   # ignorer si deja absent

    if pcfg.reprojections and not pcfg.reprojections_done:
        # Reprojections demandees mais non terminees : supprimer
        try:
            Path(pcfg.prj_hed_fname).unlink(missing_ok=True)
            Path(pcfg.prj_img_fname).unlink(missing_ok=True)
        except Exception:
            pass

    return 0   # EXIT_SUCCESS (comme en C++)


# =============================================================================
# PrintProgramConfig
# =============================================================================

def PrintProgramConfig(pcfg):
    """
    Affiche la configuration complete du programme sur stdout.
    Equivalent C++ PrintProgramConfig dans BKPR_Analysis.cpp.

    POURQUOI ?
    Avant de lancer le calcul, BKPR affiche un recapitulatif de la
    configuration pour permettre a l'utilisateur de verifier les
    parametres. Affiche aussi les dimensions calculees (taille image,
    memoire necessaire).

    Entree  : pcfg (ProgramConfig) — rempli par AnalyseConfig
    Sortie  : aucune (affichage sur stdout)
    """
    from bkpr_header import B2S   # import local pour eviter import circulaire

    # Calcul de la memoire necessaire pour la carte 3D
    # 4 octets par voxel (float32), converti en megaoctets
    map_size_mb = pcfg.map_n_pixels * 4 / 1048576.0   # 1 MiB = 1024^2 octets

    print(" " + "="*56)
    # Symetrie moleculaire choisie
    print(f"   Symmetry                        : {pcfg.sym_name}")
    # Type de filtre frequentiel (HAMMING ou LINEAR)
    print(f"   Hamming function                : {pcfg.hf_name}")
    # Facteur de fenetre : rayon du filtre = hwf * box_size / 2
    print(f"   Hamming window factor           : {pcfg.hwf}")
    # Nom du fichier d'images d'entree
    print(f"   Input 2D projections file       : {pcfg.img_fname}")
    # Source des angles : header IMAGIC (YES) ou fichier PLT (NO)
    print(f"   Read Eulers from file header    : {B2S(pcfg.header_angles)}")
    if not pcfg.header_angles:
        print(f"   PLT file name                   : {pcfg.plt_fname}")
    # Ponderation de Voronoi activee ?
    print(f"   Compute projections weights     : {B2S(pcfg.compute_weights)}")
    if pcfg.compute_weights:
        print(f"   Weights file name               : {pcfg.weights_fname}")
    # Fichier de sortie de la carte 3D
    print(f"   Output 3D reconstruction file   : {pcfg.map_fname}")
    # Calcul des reprojections (pour validation)
    print(f"   Compute reprojections           : {B2S(pcfg.reprojections)}")
    if pcfg.reprojections:
        print(f"   Output reprojections file name  : {pcfg.prj_fname}")
    print()
    print(f"   Number of images                : {pcfg.n_img}")
    print(f"   Number of asymmetric units      : {pcfg.n_asym_units}")
    print(f"   Number of backprojections       : {pcfg.full_n_img}")
    print(f"   Image size                      : {pcfg.img_sx}x{pcfg.img_sy}")
    print(f"   3D reconstruction size (Mbytes) : {map_size_mb:.2f}")
    print(" " + "="*56)

# EOF
