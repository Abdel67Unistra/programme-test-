"""
=============================================================================
bkpr_header.py — Equivalent de BKPR.h (C++ Igor M. Orlov, IGBMC)
=============================================================================
Reference : Orlov & Klaholz, AIMS Biophysics 13(1):111-130 (2026)
Auteur    : Cheriet Abdelmalek — M1 Stats UFR Strasbourg / Stage IGBMC

ROLE DE CE FICHIER
------------------
Fichier central du projet. Il definit :
  1. La constante Pi (50 decimales, comme en C++)
  2. Les fonctions utilitaires (conversion angles, bool->str)
  3. La structure ProgramConfig (configuration complete du programme)
  4. Toutes les operations matricielles 3D (rotation, composition, ...)

UTILISE PAR : bkpr_main.py, bkpr_weighing.py, bkpr_backprojection.py,
              bkpr_analysis.py
"""

import math  # bibliotheque standard Python : sin, cos, sqrt, pi


# =============================================================================
# CONSTANTE Pi
# Equivalent de la constante Pi definie dans BKPR.h
# =============================================================================

# Pi avec 50 decimales — meme precision que le C++ de Igor Orlov
# POURQUOI ? Les calculs d'aires spheriques (formule de Girard) et les
# conversions degres/radians exigent une valeur de Pi precise.
# Utilisee dans :
#   D2R  : angle_rad = angle_deg * Pi / 180
#   R2D  : angle_deg = angle_rad * 180 / Pi
#   SphericalTriangleArea : Aire = A1 + A2 + A3 - Pi
#   WriteToFile : reference 4*Pi/n_asym_units
Pi = 3.1415926535897932384626433832795028841971693993751


# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

def B2S(value):
    """
    Convertit un booleen Python en chaine "YES" ou "NO".
    Equivalent C++ inline B2S() dans BKPR.h.

    POURQUOI ?
    L'interface utilisateur de BKPR affiche la configuration avec YES/NO.
    Ex : "Read Eulers from file header : YES"
    Utilisee dans PrintProgramConfig (bkpr_analysis.py).

    Entree  : value (bool)
    Sortie  : "YES" si True, "NO" si False
    """
    return "YES" if value else "NO"   # operateur ternaire Python


def S2B(string):
    """
    Convertit une chaine "YES"/"NO" en booleen Python.
    Equivalent C++ inline S2B() dans BKPR.h.

    POURQUOI ?
    Lecture du fichier de configuration .dff dont les valeurs sont
    sous forme YES/NO.

    Entree  : string (str) — ex. "YES", "NO", "yes", "no"
    Sortie  : False si "YES" (insensible a la casse), True sinon
    """
    return string.upper() != "YES"    # upper() pour ignorer la casse


def D2R(angle):
    """
    Convertit des degres en radians : rad = deg * Pi / 180.
    Equivalent C++ inline D2R() dans BKPR.h.

    POURQUOI ?
    Tous les angles d'Euler (alpha, beta, gamma) sont stockes en degres
    dans les fichiers IMAGIC. Les fonctions trigonometriques Python
    (math.sin, math.cos) attendent des radians.

    Utilisee dans :
      - ReadAllAnglesFromHED/PLT : calcul de x3, y3, z3
          x3 = sin(D2R(beta)) * cos(D2R(gamma)) * 100000
      - MakeRotationMatrix : conversion des 3 angles d'Euler
      - AddRotationAroundAxis : conversion des angles de rotation axiale
      - AngDistance : calcul de la distance angulaire sur S²

    Entree  : angle (float) — angle en degres
    Sortie  : float — angle en radians
    """
    return angle * Pi / 180.0         # formule exacte, sans approximation


def R2D(angle):
    """
    Convertit des radians en degres : deg = rad * 180 / Pi.
    Equivalent C++ inline R2D() dans BKPR.h.

    POURQUOI ?
    Utilisee pour afficher ou sauvegarder des angles en degres
    apres des calculs trigonometriques internes en radians.

    Entree  : angle (float) — angle en radians
    Sortie  : float — angle en degres
    """
    return angle * 180.0 / Pi         # inverse exact de D2R


# =============================================================================
# ALIASES DE TYPES
# Equivalent des typedef dans BKPR.h
# =============================================================================

# En C++ : typedef double Vector[3]
# En Python : une liste ordinaire [x, y, z]
# Utilise pour les vecteurs 3D dans MapVector et les angles d'Euler
Vector = list

# En C++ : typedef double RotationMatrix[9]
# En Python : une liste de 9 flottants (matrice 3x3 stockee ligne par ligne)
# Indices : m[0..2] = 1ere ligne, m[3..5] = 2eme, m[6..8] = 3eme
RotationMatrix = list


# =============================================================================
# CLASSE ProgramConfig
# Equivalent de struct ProgramConfig dans BKPR.h
# =============================================================================

class ProgramConfig:
    """
    Configuration complete du programme BKPR.
    Equivalent de struct ProgramConfig dans BKPR.h.

    POURQUOI CETTE CLASSE ?
    En C++, ProgramConfig est une structure passee par reference a toutes
    les fonctions. Elle regroupe TOUTES les donnees du programme :
    parametres utilisateur, noms de fichiers, descripteurs de fichiers,
    buffers memoire, matrices de symetrie, variables de travail.

    En Python, c'est une classe dont l'instance unique est passee a
    toutes les fonctions sous le nom 'pcfg'.

    CYCLE DE VIE :
      1. Creee dans main() avec les valeurs par defaut
      2. Completee par AnalyseConfig() (dimensions, symetrie, noms)
      3. Resources allouees par GrabAllResources() (fichiers, buffers)
      4. Utilisee par ComputeWeights(), CreateFilter(), ComputeSymmetry()
      5. Boucle principale : ReadImage() -> PerformImageFiltration()
         -> PerformBackprojectionUsingSymmetry()
      6. Nettoyage par ClearProgramConfig()
    """

    def __init__(self):

        # ---------------------------------------------------------------
        # DRAPEAUX D'ETAT
        # Indiquent si les phases de calcul sont terminees
        # ---------------------------------------------------------------

        # True apres WriteMapFile() : la carte 3D a ete ecrite sur disque
        self.reconstruction_done = False

        # True apres toutes les reprojections (si demandees)
        self.reprojections_done = False

        # ---------------------------------------------------------------
        # PARAMETRES UTILISATEUR (lus dans le fichier .dff de config)
        # ---------------------------------------------------------------

        # Symetrie moleculaire : "C1" (aucune), "C5", "D2", "T", "O", "I"
        # Determine n_asym_units et les matrices de rotation de symetrie
        self.sym_name = "C1"

        # Type de filtre frequentiel : "HAMMING" (quadratique) ou "LINEAR"
        # HAMMING : H(r) = (1-c)*r^2/rmax^2 + c   (plus doux, moins de bruit)
        # LINEAR  : H(r) = (1-c)*r/rmax   + c
        self.hf_name = "HAMMING"

        # Facteur de fenetre de Hamming : rayon_filtre = hwf * box_size / 2
        # 0.0 = pas de filtre, 1.0 = filtre jusqu'au coin de la boite
        self.hwf = 0.5

        # True = lire les angles depuis l'en-tete IMAGIC (.hed)
        # False = lire les angles depuis un fichier texte (.plt)
        self.header_angles = True

        # True = appliquer un masque circulaire (zeros en dehors de l'image)
        self.automasking = True

        # True = calculer les reprojections apres la reconstruction 3D
        self.reprojections = False

        # True = sauvegarder des fichiers de sortie supplementaires
        self.full_output = False

        # True = calculer les poids de Voronoi avant la reconstruction
        # Appelle ComputeWeights() dans bkpr_weighing.py
        self.compute_weights = False

        # Nom de base du fichier d'images d'entree (sans extension)
        # -> img_hed_fname = img_fname + ".hed"
        # -> img_img_fname = img_fname + ".img"
        self.img_fname = ""

        # Nom du fichier angles texte (si header_angles = False)
        self.plt_fname = ""

        # Nom de base de la carte 3D de sortie
        self.map_fname = "map_3d"

        # Nom de base des reprojections de sortie
        self.prj_fname = "prj"

        # Chemin complet du fichier de poids Voronoi
        self.weights_fname = "weights.txt"

        # ---------------------------------------------------------------
        # DIMENSIONS (calculees par AnalyseConfig)
        # ---------------------------------------------------------------

        # Resolution en Angstroms par pixel (lue dans l'en-tete IMAGIC)
        self.resolution = 0.0

        # Nombre total de projections dans le fichier d'images
        self.n_prj = 0

        # Dimensions des images 2D en pixels
        self.img_sx = 0        # largeur (nombre de colonnes)
        self.img_sy = 0        # hauteur (nombre de lignes)
        self.img_n_pixels = 0  # img_sx * img_sy

        # Cote de la carte 3D = max(img_sx, img_sy)
        self.map_size = 0

        # Cote de la boite paddee = map_size * sqrt(3) + 16
        # La diagonale 3D d'un cube de cote map_size vaut map_size*sqrt(3).
        # La boite doit etre assez grande pour que toute retroprojetion
        # tienne dans l'image, quelle que soit l'orientation.
        self.box_size = 0

        # Padding (zeros) ajoutes autour de l'image dans la boite
        # pad_sx = (box_size - img_sx) / 2 + 1  (horizontal)
        # pad_sy = (box_size - img_sy) / 2 + 1  (vertical)
        self.pad_sx = 0
        self.pad_sy = 0

        # Dimensions de la boite et de la carte en pixels
        self.box_n_pixels = 0  # box_size^2
        self.map_n_pixels = 0  # map_size^3

        # ---------------------------------------------------------------
        # SYMETRIE MOLECULAIRE
        # ---------------------------------------------------------------

        # Code interne de symetrie (ord de la lettre) :
        # ord('N')=78 aucune, ord('C')=67, ord('D')=68,
        # ord('T')=84, ord('O')=79, ord('I')=73
        self.sym_id = ord('N')

        # Nombre d'unites asymetriques :
        # C1:1, C5:5, D6:12, T:12, O:24, I:60
        self.n_asym_units = 1

        # Nombre d'images dans le fichier (lu par GetNumberOfBoxesIMAGIC)
        self.n_img = 0

        # Nombre total de retroprojections = n_img * n_asym_units
        self.full_n_img = 0

        # Portion de la carte a calculer :
        # 1 = carte complete, 4 = seul un quart (symetries T,O,I)
        self.map_part = 1

        # ---------------------------------------------------------------
        # NOMS DE FICHIERS COMPLETS (generes par AnalyseConfig)
        # ---------------------------------------------------------------

        self.img_hed_fname  = ""   # chemin .hed images entree
        self.img_img_fname  = ""   # chemin .img images entree
        self.map_hed_fname  = ""   # chemin .hed carte 3D sortie
        self.map_img_fname  = ""   # chemin .img carte 3D sortie
        self.prj_hed_fname  = ""   # chemin .hed reprojections
        self.prj_img_fname  = ""   # chemin .img reprojections
        self.plt_dat_fname  = ""   # chemin .plt angles
        self.temp_hed_fname = ""   # chemin .hed temporaire

        # ---------------------------------------------------------------
        # DESCRIPTEURS DE FICHIERS (ouverts par GrabAllResources)
        # ---------------------------------------------------------------

        self.img_hed      = None  # fichier .hed ouvert en lecture binaire
        self.img_img      = None  # fichier .img ouvert en lecture binaire
        self.plt          = None  # fichier .plt ouvert (si necessaire)
        self.prj_hed      = None  # fichier .hed reprojections (ecriture)
        self.prj_img      = None  # fichier .img reprojections (ecriture)
        self.weights_file = None  # fichier poids (lecture pendant la FBP)
        self.temp_img_hed = None  # fichier .hed temporaire

        # ---------------------------------------------------------------
        # BUFFERS MEMOIRE (alloues par GrabAllResources)
        # ---------------------------------------------------------------

        # mask : array (box_size, box_size) float32
        # 1.0 dans la zone image (pad_sy..box-pad_sy, pad_sx..box-pad_sx)
        # 0.0 en zone de padding — applique apres IFFT pour supprimer les
        # artefacts de bord
        self.mask = None

        # filter : array (box_size, box_size) float64
        # Filtre de Hamming dans l'espace de Fourier :
        #   H(r) = (1-c)*r^2/rmax^2 + c  si r <= rmax
        #   H(r) = 1                      si r > rmax
        # c = 0.01 (valeur minimale du filtre, evite de mettre a zero)
        # Multiplie les coefficients de Fourier apres FFT
        self.filter = None

        # image : array complexe (box_size, box_size) complex64
        # Image courante chargee, paddee de zeros, puis filtree par FFT
        self.image = None

        # map : array 1D de taille map_size^3, float64
        # Carte de densite 3D en cours de construction par retroprojetion
        self.map = None

        # reprojection : array complexe (box_size, box_size)
        # Utilise uniquement si pcfg.reprojections = True
        self.reprojection = None

        # ---------------------------------------------------------------
        # MATRICES DE ROTATION DE SYMETRIE
        # ---------------------------------------------------------------

        # Liste de n_asym_units matrices [9 float] (stockees ligne par ligne)
        # Calculees par ComputeSymmetry dans bkpr_backprojection.py
        # Utilisees dans PerformBackprojectionUsingSymmetry pour appliquer
        # chaque operation de symetrie moleculaire
        self.sym_matrices = []

        # Plans FFT (en C++, utilises avec libfftw3)
        # En Python, on utilise numpy.fft qui ne necessite pas de plans
        self.forward_plan  = None
        self.backward_plan = None

        # ---------------------------------------------------------------
        # VARIABLES DE TRAVAIL (mises a jour pour chaque image)
        # ---------------------------------------------------------------

        # Poids de Voronoi de l'image courante (lu depuis weights.txt)
        # = w_k = Aire(V_k) / mass_k
        # Multiplie l'image avant la FFT : image *= 1000 * weight
        self.weight = 1.0

        # Angles d'Euler de l'image courante [alpha, beta, gamma] en degres
        # Lus par ReadAllAnglesFromHED ou ReadAllAnglesFromPLT
        self.angles = [0.0, 0.0, 0.0]

        # Vecteurs directeurs pour la retroprojetion incrementale :
        # lbb = coin bas-gauche-bas de la carte dans le repere image
        # d_x = pas selon l'axe X de la carte (dans le repere image)
        # d_y = pas selon l'axe Y de la carte (dans le repere image)
        # d_z = pas selon l'axe Z de la carte (dans le repere image)
        # Ces 4 vecteurs sont calcules une fois par image par MapVector,
        # puis utilises dans la triple boucle de retroprojetion.
        self.lbb = [0.0, 0.0, 0.0]  # coin bas-gauche-bas
        self.d_x = [1.0, 0.0, 0.0]  # vecteur directeur axe X
        self.d_y = [0.0, 1.0, 0.0]  # vecteur directeur axe Y
        self.d_z = [0.0, 0.0, 1.0]  # vecteur directeur axe Z

        # Erreur quadratique de retroprojetion (si reprojections actives)
        self.error_3d = 0.0

        # Compteurs pour la barre de progression (* par 10%)
        self.n_counter      = 0   # nombre de retroprojections effectuees
        self.percentage     = 0   # pourcentage courant
        self.old_percentage = 0   # pourcentage precedent (pour l'affichage)
        self.star_counter   = 0   # nombre d'etoiles affichees

        # True si ComputeWeights a reussi et les poids sont disponibles
        self.actual_weighing = False

        # Endianness detecte depuis le fichier .hed
        # '<' = little-endian (Linux x86, Windows) — C++ lit nativement
        # '>' = big-endian (SGI, SUN, HP, IBM)
        # Detecte automatiquement dans GrabAllResources
        self.endianness = '<'  # defaut little-endian


# =============================================================================
# OPERATIONS MATRICIELLES
# Equivalent des fonctions de BKPR_BackProjection.cpp (debut du fichier)
# Groupees ici car utilisees dans bkpr_weighing.py et bkpr_backprojection.py
# =============================================================================

def ResetMatrix(m):
    """
    Remet la matrice m a l'identite I_3.
    Equivalent C++ ResetMatrix, BKPR_BackProjection.cpp lignes 29-33.

    POURQUOI ?
    Toutes les matrices de rotation sont initialisees a I_3 avant
    d'y appliquer des rotations successives avec MapMatrix.

    MATHEMATIQUE :
        I_3 = [[1,0,0],[0,1,0],[0,0,1]]
    Stockee ligne par ligne : m = [1,0,0, 0,1,0, 0,0,1]

    Entree  : m (list[9]) modifiee en place
    Sortie  : m = identite
    """
    for i in range(9):       # mettre tous les elements a 0
        m[i] = 0.0
    m[0] = m[4] = m[8] = 1.0  # diagonale principale = 1


def CopyMatrix(dst, src):
    """
    Copie element par element la matrice src dans dst.
    Equivalent C++ CopyMatrix, BKPR_BackProjection.cpp lignes 35-39.

    POURQUOI ?
    En Python, `dst = src[:]` est equivalent mais ne met pas a jour
    dst en place si dst est deja une reference. CopyMatrix garantit
    la copie en place, comme en C++ avec memcpy.

    Utilisee dans ComputeSymmetry pour sauvegarder l'etat de la
    matrice de rotation avant de l'incrementer.

    Entrees : dst, src (list[9]) — dst modifie en place
    Sortie  : dst[i] = src[i] pour i in 0..8
    """
    for i in range(9):     # copie element par element
        dst[i] = src[i]


def MapVector(v, m):
    """
    Transforme le vecteur v par la matrice m en place : v <- m * v.
    Equivalent C++ MapVector, BKPR_BackProjection.cpp lignes 41-48.

    POURQUOI ?
    Utilisee dans PerformBackprojectionUsingSymmetry pour transformer
    les 4 vecteurs directeurs (lbb, d_x, d_y, d_z) :
      1. par la matrice de symetrie    : v <- sym_matrices[p] * v
      2. par la matrice de projection  : v <- projection_matrix * v

    CONVENTION C++ (colonne-majeur pour la lecture, ligne-majeur en memoire) :
        v_out[0] = v[0]*m[0] + v[1]*m[3] + v[2]*m[6]
        v_out[1] = v[0]*m[1] + v[1]*m[4] + v[2]*m[7]
        v_out[2] = v[0]*m[2] + v[1]*m[5] + v[2]*m[8]

    Entrees : v (list[3]) modifie en place, m (list[9])
    Sortie  : v = m * v (produit matrice-vecteur)
    """
    t = [0.0, 0.0, 0.0]                          # vecteur temporaire
    t[0] = v[0]*m[0] + v[1]*m[3] + v[2]*m[6]    # 1ere composante
    t[1] = v[0]*m[1] + v[1]*m[4] + v[2]*m[7]    # 2eme composante
    t[2] = v[0]*m[2] + v[1]*m[5] + v[2]*m[8]    # 3eme composante
    v[0] = t[0]; v[1] = t[1]; v[2] = t[2]        # copie dans v


def MapMatrix(mx, rm):
    """
    Compose mx avec rm a gauche : mx <- rm * mx.
    Equivalent C++ MapMatrix, BKPR_BackProjection.cpp lignes 50-63.

    POURQUOI ?
    Utilisee pour accumuler les rotations successives :
      MakeRotationMatrix : mx = I -> Rg -> Rg*Rb -> Rg*Rb*Ra
      AddRotationAroundAxis : mx = m -> R1*m -> R2*R1*m -> ...

    MATHEMATIQUE :
        (rm * mx)[i][j] = sum_k rm[i][k] * mx[k][j]
    En indexage plat (ligne par ligne) :
        ligne i, colonne j -> indice 3*i + j

    Entrees : mx (list[9]) modifie en place, rm (list[9])
    Sortie  : mx = rm * mx
    """
    tm = mx[:]                                    # sauvegarde de mx avant modification
    # Nouvelle ligne 0 de (rm * mx)
    mx[0] = tm[0]*rm[0] + tm[1]*rm[3] + tm[2]*rm[6]
    mx[1] = tm[0]*rm[1] + tm[1]*rm[4] + tm[2]*rm[7]
    mx[2] = tm[0]*rm[2] + tm[1]*rm[5] + tm[2]*rm[8]
    # Nouvelle ligne 1 de (rm * mx)
    mx[3] = tm[3]*rm[0] + tm[4]*rm[3] + tm[5]*rm[6]
    mx[4] = tm[3]*rm[1] + tm[4]*rm[4] + tm[5]*rm[7]
    mx[5] = tm[3]*rm[2] + tm[4]*rm[5] + tm[5]*rm[8]
    # Nouvelle ligne 2 de (rm * mx)
    mx[6] = tm[6]*rm[0] + tm[7]*rm[3] + tm[8]*rm[6]
    mx[7] = tm[6]*rm[1] + tm[7]*rm[4] + tm[8]*rm[7]
    mx[8] = tm[6]*rm[2] + tm[7]*rm[5] + tm[8]*rm[8]


def MakeRotationMatrix(m, angles):
    """
    Construit la matrice de rotation IMAGIC a partir des angles d'Euler.
    Equivalent C++ MakeRotationMatrix, BKPR_BackProjection.cpp lignes 65-86.

    CONVENTION IMAGIC (differente de la convention ZYZ de RELION) :
        gamma_eff = -angles[2]        (inversion du signe)
        beta_eff  = 90 - angles[1]    (colatitude -> elevation)
        alpha_eff = -angles[0]        (inversion du signe)

    MATRICES ELEMENTAIRES :
        Rg = rotation autour de Z d'angle gamma_eff
        Rb = rotation autour de Y d'angle beta_eff
        Ra = rotation autour de X d'angle alpha_eff

    COMPOSITION : m = Rg * Rb * Ra (ordre : d'abord Ra, puis Rb, puis Rg)

    MATRICES EXPLICITES :
        Rg = [[ cos g, sin g, 0],   (convention IMAGIC : +sin sur [0,1])
              [-sin g, cos g, 0],
              [  0,      0,   1]]

        Rb = [[cos b,  0, -sin b],
              [  0,    1,    0  ],
              [sin b,  0,  cos b]]

        Ra = [[ 1,    0,      0   ],
              [ 0,  cos a,  sin a ],
              [ 0, -sin a,  cos a ]]

    Entrees : m (list[9]) modifie en place, angles (list[3]) en degres
    Sortie  : m = matrice de rotation 3x3
    """
    gamma = D2R(-angles[2])        # negation + conversion en radians
    beta  = D2R(90.0 - angles[1]) # transformation colatitude->elevation + radians
    alpha = D2R(-angles[0])        # negation + conversion en radians

    # --- Construction de Rg (rotation Z) ---
    rmg = [0.0]*9
    rmg[0] =  math.cos(gamma)   # cos(g)
    rmg[1] =  math.sin(gamma)   # +sin(g) (convention IMAGIC)
    rmg[2] =  0.0
    rmg[3] = -math.sin(gamma)   # -sin(g)
    rmg[4] =  math.cos(gamma)   # cos(g)
    rmg[5] =  0.0
    rmg[6] =  0.0
    rmg[7] =  0.0
    rmg[8] =  1.0

    # --- Construction de Rb (rotation Y) ---
    rmb = [0.0]*9
    rmb[0] =  math.cos(beta)    # cos(b)
    rmb[1] =  0.0
    rmb[2] = -math.sin(beta)    # -sin(b)
    rmb[3] =  0.0
    rmb[4] =  1.0
    rmb[5] =  0.0
    rmb[6] =  math.sin(beta)    # +sin(b)
    rmb[7] =  0.0
    rmb[8] =  math.cos(beta)    # cos(b)

    # --- Construction de Ra (rotation X) ---
    rma = [0.0]*9
    rma[0] =  1.0
    rma[1] =  0.0
    rma[2] =  0.0
    rma[3] =  0.0
    rma[4] =  math.cos(alpha)   # cos(a)
    rma[5] =  math.sin(alpha)   # +sin(a)
    rma[6] =  0.0
    rma[7] = -math.sin(alpha)   # -sin(a)
    rma[8] =  math.cos(alpha)   # cos(a)

    # --- Composition m = Rg * Rb * Ra ---
    ResetMatrix(m)    # m = I
    MapMatrix(m, rmg) # m = Rg * I    = Rg
    MapMatrix(m, rmb) # m = Rb * Rg
    MapMatrix(m, rma) # m = Ra * Rb * Rg  (ordre C++ : Rg*Rb*Ra en convention colonne)


def AddRotationAroundAxis(m, angle, azimuth, colatitude):
    """
    Applique une rotation d'angle theta autour d'un axe arbitraire a m.
    Equivalent C++ AddRotationAroundAxis, BKPR_BackProjection.cpp lignes 88-140.

    POURQUOI ?
    Pour les symetries moleculaires (C5, D6, T, O, I), les axes de symetrie
    ne sont pas alignes avec X, Y ou Z. Il faut pouvoir tourner autour
    d'un axe quelconque defini par ses coordonnees spheriques.

    ALGORITHME EN 5 ETAPES :
    Pour tourner de 'angle' degres autour d'un axe de direction spherique
    (azimuth, colatitude) :
      R1 = Rz(-azimuth)            ramener l'axe dans le plan XZ
      R2 = Ry(90 - colatitude)     aligner l'axe avec X
      R3 = Rx(angle)               rotation autour de X
      R4 = Ry(-(90 - colatitude))  remettre dans le plan XZ
      R5 = Rz(azimuth)             remettre a la position originale
    m <- R5 * R4 * R3 * R2 * R1 * m

    Entrees : m (list[9]) modifie en place
              angle (float) — amplitude de rotation en degres
              azimuth (float) — azimuth de l'axe en degres
              colatitude (float) — colatitude de l'axe en degres
    Sortie  : m <- (rotation axiale) * m
    """
    angle1 = D2R(-azimuth)           # R1 : ramener l'axe dans le plan XZ
    angle2 = D2R(90.0 - colatitude)  # R2 : aligner l'axe avec X
    angle3 = D2R(angle)              # R3 : rotation de l'angle voulu autour de X
    angle4 = D2R(-90.0 + colatitude) # R4 : defaire R2
    angle5 = D2R(azimuth)            # R5 : defaire R1

    # --- R1 = Rz(angle1) ---
    rm1 = [0.0]*9
    rm1[0] =  math.cos(angle1); rm1[1] =  math.sin(angle1); rm1[2] = 0.0
    rm1[3] = -math.sin(angle1); rm1[4] =  math.cos(angle1); rm1[5] = 0.0
    rm1[6] =  0.0;              rm1[7] =  0.0;              rm1[8] = 1.0

    # --- R2 = Ry(angle2) ---
    rm2 = [0.0]*9
    rm2[0] =  math.cos(angle2); rm2[1] = 0.0; rm2[2] = -math.sin(angle2)
    rm2[3] =  0.0;              rm2[4] = 1.0; rm2[5] =  0.0
    rm2[6] =  math.sin(angle2); rm2[7] = 0.0; rm2[8] =  math.cos(angle2)

    # --- R3 = Rx(angle3) — rotation effective autour de X ---
    rm3 = [0.0]*9
    rm3[0] = 1.0; rm3[1] =  0.0;              rm3[2] =  0.0
    rm3[3] = 0.0; rm3[4] =  math.cos(angle3); rm3[5] =  math.sin(angle3)
    rm3[6] = 0.0; rm3[7] = -math.sin(angle3); rm3[8] =  math.cos(angle3)

    # --- R4 = Ry(angle4) — inverse de R2 ---
    rm4 = [0.0]*9
    rm4[0] =  math.cos(angle4); rm4[1] = 0.0; rm4[2] = -math.sin(angle4)
    rm4[3] =  0.0;              rm4[4] = 1.0; rm4[5] =  0.0
    rm4[6] =  math.sin(angle4); rm4[7] = 0.0; rm4[8] =  math.cos(angle4)

    # --- R5 = Rz(angle5) — inverse de R1 ---
    rm5 = [0.0]*9
    rm5[0] =  math.cos(angle5); rm5[1] =  math.sin(angle5); rm5[2] = 0.0
    rm5[3] = -math.sin(angle5); rm5[4] =  math.cos(angle5); rm5[5] = 0.0
    rm5[6] =  0.0;              rm5[7] =  0.0;              rm5[8] = 1.0

    # Composition m <- R5*R4*R3*R2*R1*m
    MapMatrix(m, rm1)  # m <- R1 * m
    MapMatrix(m, rm2)  # m <- R2 * R1 * m
    MapMatrix(m, rm3)  # m <- R3 * R2 * R1 * m (rotation effective)
    MapMatrix(m, rm4)  # m <- R4 * R3 * R2 * R1 * m
    MapMatrix(m, rm5)  # m <- R5 * R4 * R3 * R2 * R1 * m

# EOF
