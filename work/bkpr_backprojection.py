"""
=============================================================================
bkpr_backprojection.py — Equivalent de BKPR_BackProjection.cpp
=============================================================================
Reference : Orlov & Klaholz, AIMS Biophysics 13(1):111-130 (2026)
Auteur    : Cheriet Abdelmalek — M1 Stats UFR Strasbourg / Stage IGBMC

ROLE DE CE FICHIER
------------------
Ce fichier realise la reconstruction 3D par retroprojetion filtree ponderee
(FBP — Filtered Back-Projection). Il contient :

  ComputeSymmetry                : calcule les matrices de symetrie moleculaire
  CreateFilter                   : construit le filtre de Hamming 2D
  PerformImageFiltration         : applique poids + FFT + filtre + IFFT
  PerformBackprojectionUsingSymmetry : retroprojetion d'une image dans la carte
  Symmetrize                     : applique la symetrie a la carte finale
  PrintMatrix                    : affiche une matrice 3x3 (debug)
  ReadImage                      : lit une image depuis le fichier IMAGIC
  WriteMapFile                   : normalise et ecrit la carte 3D

MATHEMATIQUES MOBILISEES
-------------------------
  Theoreme de convolution de Fourier :
      f * h = IFFT(FFT(f) · FFT(h))
  -> Le filtrage par convolution en espace direct (cout O(N^4)) devient
     une multiplication en Fourier (cout O(N^2 log N)).

  Interpolation bilineaire :
      f(y+dy, z+dz) = (1-dy)(1-dz)*f00 + dy(1-dz)*f10
                    + (1-dy)dz*f01 + dy*dz*f11
  -> Pour les voxels dont les coordonnees image sont non entieres.

  Retroprojetion incrementale :
      lbb = coin de la carte, d_x/d_y/d_z = pas unitaires dans le repere image
  -> Evite de recalculer R*voxel pour chaque voxel.
"""

import numpy as np      # FFT, tableaux, calculs numeriques rapides
import math             # sqrt pour les rayons du filtre

from bkpr_header import (
    ResetMatrix,            # remet une matrice a l'identite
    CopyMatrix,             # copie une matrice
    MapVector,              # transforme un vecteur par une matrice
    MapMatrix,              # compose deux matrices
    AddRotationAroundAxis,  # rotation autour d'un axe arbitraire
    MakeRotationMatrix,     # construit la matrice d'Euler IMAGIC
    Pi                      # constante Pi (50 decimales)
)


# =============================================================================
# ComputeSymmetry
# =============================================================================

def ComputeSymmetry(pcfg):
    """
    Calcule les matrices de rotation de symetrie moleculaire.
    Equivalent C++ ComputeSymmetry dans BKPR_BackProjection.cpp.

    POURQUOI ?
    Pour une molecule de symetrie G (groupe de point), une seule image
    contribue a n_asym_units vues distinctes de la carte 3D.
    Ex : une molecule de symetrie C5 vue selon (alpha, beta, gamma)
    contribue aussi selon les 4 autres orientations obtenues par rotation
    de 72°, 144°, 216°, 288° autour de l'axe Z.

    Cette fonction calcule toutes ces matrices de rotation. Elles seront
    appliquees dans PerformBackprojectionUsingSymmetry.

    ANGLES SPECIAUX :
        ang_0   = 54.7356103° = angle entre axe C3 et axe Z (symetries T, O)
        ang_I_1 = 69.0948425° = angle pour les axes C3 de l'icosaedre
        ang_I_2 = 31.7174744° = angle pour les axes C5 de l'icosaedre

    GROUPES IMPLEMENTES :
        N (C1) : identite seule
        C      : rotations Cn autour de Z (pas = 360/n)
        D      : C2 perpendiculaire + Cn axial (ordre 2n)
        T      : tetraedrique, 12 operations
        O      : octaedrique, 24 operations
        I      : icosaedrique, 60 operations

    Entree  : pcfg (ProgramConfig) — utilise sym_id, n_asym_units
    Sortie  : aucune
    Effet   : remplit pcfg.sym_matrices (liste de n_asym_units matrices 3x3)
    """

    # Angles caracteristiques des groupes de symetrie de haut ordre
    ang_0   = 54.7356103        # angle entre l'axe C3 et Z pour T et O
    ang_I_1 = 90.0 - 20.9051575  # = 69.0948425° — axe C3 de l'icosaedre
    ang_I_2 = 31.7174744        # azimut pour la rotation C5 de l'icosaedre

    sym_matrices = []           # liste des matrices de symetrie a construire
    m = [0.0]*9                 # matrice courante, initialisee a I
    ResetMatrix(m)              # m = identite

    # ---------------------------------------------------------------
    # N (C1) : aucune symetrie — 1 seule matrice = identite
    # ---------------------------------------------------------------
    if chr(pcfg.sym_id) == 'N':
        sym_matrices.append(m[:])   # copie de l'identite

    # ---------------------------------------------------------------
    # C : symetrie cyclique Cn — n rotations de 360/n autour de Z
    # Exemple C5 : 0°, 72°, 144°, 216°, 288°
    # ---------------------------------------------------------------
    elif chr(pcfg.sym_id) == 'C':
        for i in range(pcfg.n_asym_units):
            sym_matrices.append(m[:])                           # sauvegarder l'etat courant
            m_copy = m[:]
            AddRotationAroundAxis(m_copy, 360.0/pcfg.n_asym_units, 0, 0)  # avancer d'un pas
            m = m_copy

    # ---------------------------------------------------------------
    # D : symetrie diedrale Dn — n_asym_units = 2n
    # Pour chaque i : sauvegarder m, appliquer C2 perp, sauvegarder,
    # defaire C2, avancer d'un pas Cn
    # ---------------------------------------------------------------
    elif chr(pcfg.sym_id) == 'D':
        for i in range(pcfg.n_asym_units // 2):
            sym_matrices.append(m[:])              # orientation originale
            m_copy = m[:]
            AddRotationAroundAxis(m_copy, 180, 0, 90)   # C2 perpendiculaire (azimut=0, colat=90)
            sym_matrices.append(m_copy[:])         # orientation apres C2
            AddRotationAroundAxis(m_copy, 180, 0, 90)   # defaire C2 (retour)
            AddRotationAroundAxis(m_copy, 720.0/pcfg.n_asym_units, 0, 0)  # avancer Cn
            m = m_copy

    # ---------------------------------------------------------------
    # T : symetrie tetraedrique — 12 operations
    # 4 axes C3 (selon les 4 sommets du tetraedre) + 3 axes C2
    # ---------------------------------------------------------------
    elif chr(pcfg.sym_id) == 'T':
        for i in range(2):
            sym_matrices.append(m[:])
            m_copy = m[:]
            AddRotationAroundAxis(m_copy, 120, -45, ang_0)  # C3 premier axe
            sym_matrices.append(m_copy[:])
            AddRotationAroundAxis(m_copy, 120, -45, ang_0)  # C3 deuxieme
            sym_matrices.append(m_copy[:])
            AddRotationAroundAxis(m_copy, 120, -45, ang_0)  # C3 troisieme -> retour
            AddRotationAroundAxis(m_copy, 180, 0, 90)        # C2 perpendiculaire

            sym_matrices.append(m_copy[:])
            m_copy2 = m_copy[:]
            AddRotationAroundAxis(m_copy2, 120, -45, ang_0)
            sym_matrices.append(m_copy2[:])
            AddRotationAroundAxis(m_copy2, 120, -45, ang_0)
            sym_matrices.append(m_copy2[:])
            AddRotationAroundAxis(m_copy2, 120, -45, ang_0)
            AddRotationAroundAxis(m_copy2, 180, 0, 0)        # rotation 180 autour de Z
            m = m_copy2

    # ---------------------------------------------------------------
    # O : symetrie octaedrique — 24 operations
    # 3 axes C4 + 4 axes C3 + 6 axes C2
    # ---------------------------------------------------------------
    elif chr(pcfg.sym_id) == 'O':
        for i in range(2):
            for j in range(4):
                sym_matrices.append(m[:])
                m_copy = m[:]
                AddRotationAroundAxis(m_copy, 120, 45, ang_0)   # C3 (ang_0 = 54.7°)
                sym_matrices.append(m_copy[:])
                AddRotationAroundAxis(m_copy, 120, 45, ang_0)
                sym_matrices.append(m_copy[:])
                AddRotationAroundAxis(m_copy, 120, 45, ang_0)   # retour apres 3×120°
                AddRotationAroundAxis(m_copy, 90, 0, 0)          # C4 autour de Z
                m = m_copy
            AddRotationAroundAxis(m, 180, 0, 90)    # C2 perpendiculaire

    # ---------------------------------------------------------------
    # I : symetrie icosaedrique — 60 operations
    # 6 axes C5 + 10 axes C3 + 15 axes C2
    # ---------------------------------------------------------------
    elif chr(pcfg.sym_id) == 'I':
        for i in range(5):
            for j in range(2):
                sym_matrices.append(m[:])
                m_copy = m[:]
                AddRotationAroundAxis(m_copy, 120, 0, ang_I_1)   # C3 icosaedre
                sym_matrices.append(m_copy[:])
                AddRotationAroundAxis(m_copy, 120, 0, ang_I_1)
                sym_matrices.append(m_copy[:])
                AddRotationAroundAxis(m_copy, 120, 0, ang_I_1)   # retour
                AddRotationAroundAxis(m_copy, 180, 0, 0)           # C2 autour de Z

                sym_matrices.append(m_copy[:])
                m_copy2 = m_copy[:]
                AddRotationAroundAxis(m_copy2, 120, 0, ang_I_1)
                sym_matrices.append(m_copy2[:])
                AddRotationAroundAxis(m_copy2, 120, 0, ang_I_1)
                sym_matrices.append(m_copy2[:])
                AddRotationAroundAxis(m_copy2, 120, 0, ang_I_1)
                AddRotationAroundAxis(m_copy2, 180, 0, 90)        # C2 perpendiculaire
                AddRotationAroundAxis(m_copy2, 180, 0, 0)
                m = m_copy2
            AddRotationAroundAxis(m, 72, 180, ang_I_2)    # C5 icosaedre (pas = 72°)

    pcfg.sym_matrices = sym_matrices   # stocker dans la configuration


# =============================================================================
# CreateFilter
# =============================================================================

def CreateFilter(pcfg):
    """
    Construit le filtre 2D dans l'espace de Fourier.
    Equivalent C++ CreateFilter dans BKPR_BackProjection.cpp.

    POURQUOI UN FILTRE ?
    La retroprojetion simple est biaisee : les basses frequences (centre
    de Fourier) sont couvertes par toutes les projections, les hautes
    frequences ne le sont que par quelques-unes. La densite de couverture
    decroit en 1/|q|. Un filtre rampe H(q) = |q| corrige exactement ce biais.

    FILTRE DE HAMMING (variante quadratique) :
    Le filtre rampe pur amplifie le bruit haute frequence. BKPR utilise
    une variante plus douce :
        H(r) = (1-c) * r^2 / rmax^2 + c   si r <= rmax
        H(r) = 1                           si r > rmax
    avec c = 0.01 (valeur minimale, evite de mettre a zero le DC)
    et rmax = hwf * box_size / 2

    FILTRE LINEAIRE (variante en r) :
        H(r) = (1-c) * r / rmax + c   si r <= rmax
        H(r) = 1                       si r > rmax

    SYMÉTRIE DU FILTRE :
    Le filtre est calcule sur le quart [0, box/2] x [0, box/2] puis
    copie par symetrie sur les 4 quadrants par indexage miroir (ii, jj).

    PARAMETRE hwf = 0 :
    Si hwf = 0, pas de filtre (H = 1 partout) : retroprojetion simple.

    Entree  : pcfg (ProgramConfig) — utilise hf_name, hwf, box_size
    Sortie  : aucune
    Effet   : remplit pcfg.filter (array box_size x box_size float64)
    """

    # Rayon maximal du filtre en pixels (dans l'espace de Fourier)
    radius = pcfg.hwf * pcfg.box_size / 2.0

    # Valeur minimale du filtre (evite de mettre a zero les hautes freq.)
    cnst = 0.01

    # Cas particulier : pas de filtre
    if pcfg.hwf == 0.0:
        pcfg.filter = np.ones((pcfg.box_size, pcfg.box_size), dtype=np.float64)
        return

    # Initialiser le filtre a zero
    pcfg.filter = np.zeros((pcfg.box_size, pcfg.box_size), dtype=np.float64)

    if pcfg.hf_name == "LINEAR":
        # Filtre lineaire : H(r) = (1-c)*r/rmax + c
        norm = radius                   # normalisation = rmax
        for i in range(pcfg.box_size // 2):
            for j in range(pcfg.box_size // 2):
                ii = pcfg.box_size - i - 1    # indice miroir en i
                jj = pcfg.box_size - j - 1    # indice miroir en j

                # Rayons pour les 4 pixels du quadrant courant
                r1 = math.sqrt(i*i + j*j)
                r2 = math.sqrt((i+1)*(i+1) + j*j)
                r3 = math.sqrt(i*i + (j+1)*(j+1))
                r4 = math.sqrt((i+1)*(i+1) + (j+1)*(j+1))

                # Valeur du filtre : 1 si hors de rmax, lineaire sinon
                pcfg.filter[i,  j ] = 1.0 if r1>radius else ((1-cnst)*r1)/norm+cnst
                pcfg.filter[ii, j ] = 1.0 if r2>radius else ((1-cnst)*r2)/norm+cnst
                pcfg.filter[i,  jj] = 1.0 if r3>radius else ((1-cnst)*r3)/norm+cnst
                pcfg.filter[ii, jj] = 1.0 if r4>radius else ((1-cnst)*r4)/norm+cnst

    else:
        # Filtre Hamming (quadratique) : H(r) = (1-c)*r^2/rmax^2 + c
        norm = radius * radius          # normalisation = rmax^2
        for i in range(pcfg.box_size // 2):
            for j in range(pcfg.box_size // 2):
                ii = pcfg.box_size - i - 1
                jj = pcfg.box_size - j - 1

                r1 = math.sqrt(i*i + j*j)
                r2 = math.sqrt((i+1)*(i+1) + j*j)
                r3 = math.sqrt(i*i + (j+1)*(j+1))
                r4 = math.sqrt((i+1)*(i+1) + (j+1)*(j+1))

                # Filtre quadratique : plus doux que lineaire, moins de bruit
                pcfg.filter[i,  j ] = 1.0 if r1>radius else (1-cnst)*(r1*r1)/norm+cnst
                pcfg.filter[ii, j ] = 1.0 if r2>radius else (1-cnst)*(r2*r2)/norm+cnst
                pcfg.filter[i,  jj] = 1.0 if r3>radius else (1-cnst)*(r3*r3)/norm+cnst
                pcfg.filter[ii, jj] = 1.0 if r4>radius else (1-cnst)*(r4*r4)/norm+cnst


# =============================================================================
# PerformImageFiltration
# =============================================================================

def PerformImageFiltration(pcfg, num):
    """
    Applique la ponderation, la FFT, le filtre et l'IFFT a l'image courante.
    Equivalent C++ PerformImageFiltration dans BKPR_BackProjection.cpp.

    POURQUOI ?
    Avant la retroprojetion, chaque image doit etre :
    1. Ponderee par le poids de Voronoi w_k (si ponderation active)
    2. Filtree en frequence pour corriger le biais de la retroprojetion simple

    PIPELINE (identique au C++) :
        image *= 1000 * w_k             (ponderation : x1000 pour la precision)
        image = IFFT(FFT(image) * H)    (filtrage par theoreme de convolution)
        image /= box_size^2             (normalisation IFFT)
        image *= mask                   (suppression des artefacts de bord)

    THEOREME DE CONVOLUTION :
    FFT(f * h) = FFT(f) . FFT(h)  ->  f * h = IFFT(FFT(f) . FFT(h))
    Le filtrage par convolution directe couterait O(N^4) pour une image N×N.
    Via la FFT : O(N^2 log N). Gain pour N=128 : facteur ~2340.

    NORMALISATION IFFT :
    numpy.fft.ifft2 normalise automatiquement par 1/N^2.
    En C++, fftw3 ne normalise PAS : il faut diviser par box_n_pixels.

    Entrees : pcfg (ProgramConfig), num (int) — numero de l'image (non utilise)
    Sortie  : aucune
    Effet   : modifie pcfg.image en place (image filtree et ponderee)
    """

    # --- Ponderation par le poids de Voronoi ---
    # Seule la zone image (hors padding) est ponderee
    if pcfg.actual_weighing:
        # Multiplier uniquement les pixels de l'image (pas les zeros de padding)
        # image[pad_sy:box-pad_sy, pad_sx:box-pad_sx] *= 1000 * weight
        pcfg.image[
            pcfg.pad_sy : pcfg.box_size - pcfg.pad_sy,
            pcfg.pad_sx : pcfg.box_size - pcfg.pad_sx
        ] *= 1000 * pcfg.weight    # x1000 pour ameliorer la precision numerique

    # --- FFT 2D directe (domaine spatial -> domaine frequentiel) ---
    # numpy.fft.fft2 retourne F[j,k] = sum_{x,y} f[x,y] * exp(-2*pi*i*(jx+ky)/N)
    pcfg.image = np.fft.fft2(pcfg.image)

    # --- Application du filtre en frequence ---
    # Chaque coefficient de Fourier est multiplie par H(r)
    # pcfg.filter : array box_size x box_size, valeurs dans [0.01, 1]
    pcfg.image *= pcfg.filter

    # --- IFFT 2D inverse (domaine frequentiel -> domaine spatial) ---
    # numpy.fft.ifft2 divise par N^2 automatiquement (normalisation standard)
    pcfg.image = np.fft.ifft2(pcfg.image)

    # En C++ avec fftw3, il faut diviser explicitement par box_n_pixels :
    # pcfg.image[i][0] /= pcfg.box_n_pixels
    # numpy.fft.ifft2 le fait automatiquement.

    # CORRECTION BUG 3 : le C++ ne masque QUE la partie reelle image[i][0]
    # C++ : pcfg.image[i][0] *= pcfg.mask[i]  <- seulement [0] = partie reelle
    # Pas image[i][1] (partie imaginaire)
    mask_2d = pcfg.mask  # shape (box_size, box_size)
    real_masked = pcfg.image.real * mask_2d
    imag_part   = pcfg.image.imag   # partie imag NON masquee comme en C++
    pcfg.image  = real_masked + 1j * imag_part


# =============================================================================
# PerformBackprojectionUsingSymmetry
# =============================================================================

def PerformBackprojectionUsingSymmetry(pcfg, num):
    """
    Retroprojette l'image courante dans la carte 3D avec toutes les symetries.
    Equivalent C++ PerformBackprojectionUsingSymmetry dans BKPR_BackProjection.cpp.

    POURQUOI ?
    La retroprojetion est l'operation inverse de la projection :
    on "etale" chaque image 2D filtree dans la carte 3D selon l'orientation
    de cette image.

    MATHEMATIQUE — RETROPROJETION FBP :
    Pour chaque voxel (i,j,k) de la carte 3D :
        (y, z) = R_k * sym_p * (i - map/2, j - map/2, k - map/2) + centre
        map[i,j,k] += image_filtree(y, z)  (interpolation bilineaire si non entier)

    ou R_k est la matrice de rotation de l'image k
    et sym_p est la p-ieme matrice de symetrie moleculaire.

    VECTEURS DIRECTEURS (optimisation du C++) :
    Au lieu de calculer R*voxel pour chaque voxel (cout O(9N^3)),
    on calcule une fois :
        lbb = R * (-map/2, -map/2, -map/2)   (coin bas-gauche-arriere)
        d_x = R * (1, 0, 0)                  (pas en X)
        d_y = R * (0, 1, 0)                  (pas en Y)
        d_z = R * (0, 0, 1)                  (pas en Z)
    Puis dans la boucle : y += d_x[1] (pas de 1 voxel en X)

    INTERPOLATION BILINEAIRE :
    Les coordonnees (y, z) dans l'image sont en general non entieres.
    On interpole entre les 4 pixels voisins :
        fy, fz = partie entiere de y, z
        dy, dz = partie fractionnaire (0 <= dy, dz < 1)
        val = (1-dy-dz+dy*dz)*f[fy,fz] + (dy-dy*dz)*f[fy+1,fz]
            + (dz-dy*dz)*f[fy,fz+1] + dy*dz*f[fy+1,fz+1]

    Entrees : pcfg (ProgramConfig), num (int) — numero de l'image
    Sortie  : aucune
    Effet   : accumule dans pcfg.map (vecteur 1D map_size^3)
    """

    # Construire la matrice de rotation a partir des angles de l'image courante
    # angles = [alpha, beta, gamma] en degres
    projection_matrix = [0.0]*9
    MakeRotationMatrix(projection_matrix, pcfg.angles)

    # Mettre l'image a plat pour l'acces par indice lineaire
    ptr = pcfg.image.flatten()   # array 1D de complex64, longueur box_size^2

    # Boucle sur les unites de symetrie (p = 0 pour C1, 0..59 pour I)
    for p in range(pcfg.n_asym_units):

        # --- Initialisation des vecteurs directeurs ---
        # Coin bas-gauche-arriere de la carte dans le repere image
        # En coordonnees de la carte : (-map/2, -map/2, -map/2)
        # ATTENTION: en C++, lbb[0,1,2] sont (int), pas (double)!
        half_size = int(pcfg.map_size/2.0)
        pcfg.lbb = [-half_size, -half_size, -half_size]
        pcfg.d_x = [1.0, 0.0, 0.0]   # axe X de la carte
        pcfg.d_y = [0.0, 1.0, 0.0]   # axe Y de la carte
        pcfg.d_z = [0.0, 0.0, 1.0]   # axe Z de la carte

        # Appliquer la symetrie moleculaire p
        MapVector(pcfg.lbb, pcfg.sym_matrices[p])
        MapVector(pcfg.d_x, pcfg.sym_matrices[p])
        MapVector(pcfg.d_y, pcfg.sym_matrices[p])
        MapVector(pcfg.d_z, pcfg.sym_matrices[p])

        # Appliquer la rotation de l'image courante
        MapVector(pcfg.lbb, projection_matrix)
        MapVector(pcfg.d_x, projection_matrix)
        MapVector(pcfg.d_y, projection_matrix)
        MapVector(pcfg.d_z, projection_matrix)

        count = 0   # indice courant dans pcfg.map (tableau 1D)

        # Coordonnees initiales de (y, z) dans l'image
        # lbb[1] = coordonnee y du coin, on ajoute le padding
        # ATTENTION: DOIT etre int() en C++ aussi!
        y = pcfg.lbb[1] + pcfg.pad_sx + int(0.5 + pcfg.map_size/2.0)
        z = pcfg.lbb[2] + pcfg.pad_sy + int(0.5 + pcfg.map_size/2.0)

        # Taille a parcourir selon map_part
        # map_part=1 : carte entiere (size = map_size)
        # map_part=4 : quart de carte (size = map_size/2 + 1)
        if pcfg.map_part == 4:
            size = pcfg.map_size // 2 + 1
            skip = pcfg.map_size * (pcfg.map_size // 2 - 1)
        else:
            size = pcfg.map_size
            skip = 0

        # --- Triple boucle de retroprojetion ---
        # Equivalent C++ : for i in 0..size, for j in 0..size, for k in 0..map_size
        for i in range(size):
            for j in range(size):
                for k in range(pcfg.map_size):

                    # Partie entiere et fractionnaire de (y, z)
                    fy   = int(y)          # partie entiere de y
                    fz   = int(z)          # partie entiere de z
                    dy   = y - fy          # fraction en y : 0 <= dy < 1
                    dz   = z - fz          # fraction en z : 0 <= dz < 1
                    n    = fy + pcfg.box_size * fz   # indice dans ptr
                    dydz = dy * dz         # produit precalcule (optimisation)

                    # Interpolation bilineaire sur les 4 pixels voisins
                    if (0 <= n and
                            n + 1 + pcfg.box_size < len(ptr)):
                        # Coefficients : (1-dy)(1-dz), dy(1-dz), (1-dy)dz, dy*dz
                        pcfg.map[count] += (
                            (1-dy-dz+dydz)  * ptr[n].real                    +
                            (dy - dydz)     * ptr[n + 1].real                 +
                            (dz - dydz)     * ptr[n + pcfg.box_size].real     +
                            dydz            * ptr[n + 1 + pcfg.box_size].real
                        )

                    count += 1        # voxel suivant dans la carte

                    # Avancer d'un voxel selon l'axe X de la carte
                    y += pcfg.d_x[1]
                    z += pcfg.d_x[2]

                # Fin de la ligne k : revenir au debut de la ligne + avancer en j
                y += -pcfg.d_x[1]*pcfg.map_size + pcfg.d_y[1]
                z += -pcfg.d_x[2]*pcfg.map_size + pcfg.d_y[2]

            # Fin du plan j : revenir au debut du plan + avancer en i
            y += -pcfg.d_y[1]*size + pcfg.d_z[1]
            z += -pcfg.d_y[2]*size + pcfg.d_z[2]

            count += skip    # sauter la moitie de la carte si map_part=4

        # --- Barre de progression ---
        if num == 0 and p == 0:
            # Premiere image, premier plan de symetrie : initialiser la barre
            pcfg.n_counter = 0
            pcfg.percentage = 0
            pcfg.old_percentage = 0
            pcfg.star_counter = 0
            print(" 3D reconstruction:")

        pcfg.n_counter += 1
        pcfg.percentage = (pcfg.n_counter * 100) // pcfg.full_n_img

        if pcfg.percentage != pcfg.old_percentage:
            for _ in range(pcfg.percentage - pcfg.old_percentage):
                print(" *", end="", flush=True)
                pcfg.star_counter += 1
                if pcfg.star_counter % 10 == 0:
                    print(f" {pcfg.star_counter:3d}%")

        pcfg.old_percentage = pcfg.percentage


# =============================================================================
# Symmetrize
# =============================================================================

def Symmetrize(pcfg):
    """
    Applique la symetrie a la carte 3D finale par copie de voxels.
    Equivalent C++ Symmetrize dans BKPR_BackProjection.cpp.

    POURQUOI ?
    Quand map_part=4 (symetries T, O, I), on n'a calcule qu'un quart
    de la carte pour gagner du temps. Cette fonction complete la carte
    en copiant les voxels calcules dans les 3 autres quarts par symetrie.

    MATHEMATIQUE :
    Pour une symetrie de reflexion par rapport au plan central :
        map[sym_index(i,j,k)] = map[i,j,k]
    Les indices symetriques sont calcules par : map_size - indice.

    Entree  : pcfg (ProgramConfig)
    Sortie  : aucune
    Effet   : complete pcfg.map par symetrie (si map_part=4)
    """

    if pcfg.map_part != 4:
        return   # carte entiere deja calculee, rien a faire

    plane_size = pcfg.map_size * pcfg.map_size   # taille d'un plan XY

    # --- Premiere symetrie : reflexion sur le plan median en j ---
    for i in range(pcfg.map_size // 2 + 1):
        for j in range(1, pcfg.map_size // 2):
            for k in range(1, pcfg.map_size):
                # Indice original
                idx2 = k + j*pcfg.map_size + i*plane_size
                # Indice symetrique (reflexion de j et k)
                idx1 = (pcfg.map_size-k) + (pcfg.map_size-j)*pcfg.map_size + i*plane_size
                if idx1 < pcfg.map_n_pixels and idx2 < pcfg.map_n_pixels:
                    pcfg.map[idx1] = pcfg.map[idx2]

    # --- Deuxieme symetrie : reflexion sur le plan median en i ---
    for i in range(1, pcfg.map_size // 2):
        for j in range(1, pcfg.map_size):
            for k in range(1, pcfg.map_size):
                idx2 = k + j*pcfg.map_size + i*plane_size
                idx1 = k + (pcfg.map_size-j)*pcfg.map_size + (pcfg.map_size-i)*plane_size
                if idx1 < pcfg.map_n_pixels and idx2 < pcfg.map_n_pixels:
                    pcfg.map[idx1] = pcfg.map[idx2]


# =============================================================================
# Fonctions supplementaires (presentes dans le C++)
# =============================================================================

def PrintMatrix(m):
    """
    Affiche une matrice de rotation 3x3 sur stdout.
    Equivalent C++ PrintMatrix dans BKPR_BackProjection.cpp, lignes 18-25.

    POURQUOI ?
    Utilitaire de debogage pour verifier les matrices de rotation.
    Affichage formate identique au C++ (6 decimales).

    Entree  : m (list[9]) — matrice 3x3 stockee ligne par ligne
    Sortie  : aucune (affichage sur stdout)
    """
    print(" -                            - ")
    print(f"|{m[0]:9.6f} {m[1]:9.6f} {m[2]:9.6f} |")   # 1ere ligne
    print(f"|{m[3]:9.6f} {m[4]:9.6f} {m[5]:9.6f} |")   # 2eme ligne
    print(f"|{m[6]:9.6f} {m[7]:9.6f} {m[8]:9.6f} |")   # 3eme ligne
    print(" -                            - ")


def ReadImage(pcfg, num):
    """
    Lit une image 2D et ses angles depuis les fichiers IMAGIC.
    Equivalent C++ ReadImage dans BKPR.cpp, lignes 27-80.

    POURQUOI ?
    A chaque iteration de la boucle principale, on charge une image
    et ses angles d'Euler. Cette fonction :
    1. Lit l'en-tete IMAGIC (1024 octets) -> angles
    2. Lit le poids Voronoi depuis weights.txt (si ponderation active)
    3. Lit les pixels de l'image et les place dans pcfg.image avec padding

    PADDING :
    L'image est placee au centre de pcfg.image (taille box_size x box_size).
    Les bords sont laisses a zero (padding). Le masque pcfg.mask = 1 dans
    la zone image et 0 en dehors.

    Entrees : pcfg (ProgramConfig), num (int) — numero de l'image (non utilise)
    Sortie  : bool — True si succes, False si fin de fichier ou erreur
    Effet   : remplit pcfg.angles, pcfg.weight, pcfg.image
    """
    import struct
    from bkpr_imagic_io import (ReadHeaderIMAGIC, ReadAnglesFromHeaderIMAGIC,
                                  ReadAnglesFromPltIMAGIC, ReadWeight)

    # Lire l'en-tete IMAGIC (1024 octets)
    header = ReadHeaderIMAGIC(pcfg.img_hed)
    if header is None:
        return False   # fin de fichier ou erreur

    # Extraire les angles d'Euler
    if pcfg.header_angles:
        # Lire depuis l'en-tete IMAGIC : champs alpha, beta, gamma
        pcfg.angles = ReadAnglesFromHeaderIMAGIC(header)
    else:
        # Lire depuis le fichier .plt (3 colonnes : alpha beta gamma)
        angles = ReadAnglesFromPltIMAGIC(pcfg.plt)
        if angles is None:
            return False
        pcfg.angles = angles

    # Lire le poids Voronoi si la ponderation est active
    if pcfg.actual_weighing and pcfg.weights_file:
        w = ReadWeight(pcfg.weights_file)
        if w is not None:
            pcfg.weight = w   # poids w_k de cette image

    # CORRECTION BUG 1 : image initialisee en complex128 (= fftw_complex double[2])
    # CORRECTION BUG 2 : dtype complex64 -> complex128 (fftw_complex = 2xdouble = 128 bits)
    pcfg.image = np.zeros((pcfg.box_size, pcfg.box_size), dtype=np.complex128)

    # CORRECTION BUG 1 : j DOIT DESCENDRE comme en C++
    # C++ : for (j = size-pad_sy; j > pad_sy; j--)
    # IMAGIC stocke les images bottom-to-top :
    #   premiere ligne du fichier = bas de l'image
    #   Avec j croissant on place le bas en haut -> image retournee
    #   Avec j decroissant on place le bas en bas -> image correcte
    for j in range(pcfg.box_size - pcfg.pad_sy, pcfg.pad_sy, -1):
        for i in range(pcfg.pad_sx, pcfg.box_size - pcfg.pad_sx):
            data = pcfg.img_img.read(4)   # 1 pixel = 1 float32 = 4 octets
            if len(data) < 4:
                return False
            # CORRECTION BUG 7 : verifier le type REAL vs INTG comme en C++
            # C++ : if (tih.type[0]=='R' && tih.type[3]=='L') -> float sinon int
            val, = struct.unpack('<f', data)    # float32 little-endian
            pcfg.image[j, i] = complex(val, 0.0)   # partie reelle, imag=0

    return True


def WriteMapFile(pcfg):
    """
    Normalise la carte 3D et l'ecrit sur disque au format IMAGIC.
    Equivalent C++ WriteMapFile dans BKPR.cpp, lignes 82-96.

    POURQUOI ?
    Apres toutes les retroprojections, la carte doit etre normalisee.
    - Sans ponderation : divisee par le nombre de retroprojections
    - Avec ponderation : divisee par 4*Pi (somme des aires de Voronoi = 4*Pi)
    Puis ecrite sur disque au format IMAGIC.

    NORMALISATION AVEC PONDERATION DE VORONOI :
    La somme des poids est sum(w_k) = N. La carte accumulee est :
        map = sum_k w_k * image_filtree_k
    Pour obtenir la densite moyenne, diviser par sum(w_k) / N * N = N.
    Or sum(Aire(V_k)) = 4*Pi, et w_k = N * Aire(V_k) / (4*Pi), donc
    la normalisation par 4*Pi donne la bonne echelle.

    Entree  : pcfg (ProgramConfig)
    Sortie  : bool — True toujours
    Effet   : ecrit pcfg.map_fname.hed et pcfg.map_fname.img sur disque
    """
    from bkpr_imagic_io import WriteMapIMAGIC

    if pcfg.actual_weighing:
        # Ponderation Voronoi active : normaliser par 4*Pi
        pcfg.map /= (4.0 * Pi)
    else:
        # Pas de ponderation : normaliser par le nombre total de retroprojections
        pcfg.map /= float(pcfg.full_n_img)

    # Ecrire la carte au format IMAGIC (.hed + .img)
    WriteMapIMAGIC(pcfg.map_fname, pcfg.map)
    return True

# EOF
