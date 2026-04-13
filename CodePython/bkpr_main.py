"""
=============================================================================
bkpr_main.py — Equivalent de BKPR.cpp (C++ Igor M. Orlov, IGBMC)
=============================================================================
Reference : Orlov & Klaholz, AIMS Biophysics 13(1):111-130 (2026)
Auteur    : Cheriet Abdelmalek — M1 Stats UFR Strasbourg / Stage IGBMC

ROLE DE CE FICHIER
------------------
Programme principal. Orchestre le pipeline complet de reconstruction 3D
cryo-EM par retroprojetion filtree ponderee (FBP + Voronoi).

PIPELINE COMPLET :
  1. Lire les arguments / fichier de config (.dff)
  2. AnalyseConfig  : calculer toutes les dimensions
  3. PrintProgramConfig : afficher la configuration
  4. ComputeWeights [optionnel] : calculer les poids de Voronoi
  5. GrabAllResources : allouer memoire, ouvrir fichiers
  6. CreateFilter   : construire le filtre de Hamming 2D
  7. ComputeSymmetry: calculer les matrices de symetrie moleculaire
  8. BOUCLE sur les N images :
       ReadImage                        : charger image + angles + poids
       PerformImageFiltration           : ponderation + FFT + filtre + IFFT
       PerformBackprojectionUsingSymmetry: accumuler dans la carte 3D
  9. Symmetrize     : completer la carte par symetrie (si map_part=4)
 10. WriteMapFile   : normaliser et ecrire la carte 3D
 11. [optionnel] Reprojections : compare la reconstruction aux images originales
 12. ClearProgramConfig : fermer fichiers, liberer ressources

UTILISATION :
  python bkpr_main.py <fichier_config.dff>
  python bkpr_main.py --help
"""

import sys    # argv, exit : arguments de la ligne de commande
import time   # time() : mesure du temps d'execution

# --- Imports depuis les autres modules du projet ---
from bkpr_header import ProgramConfig, B2S   # configuration et utilitaires

from bkpr_imagic_io import (
    ReadHeaderIMAGIC,              # lit un en-tete IMAGIC (1024 octets)
    ReadAnglesFromHeaderIMAGIC,    # extrait alpha,beta,gamma de l'en-tete
    ReadAnglesFromPltIMAGIC,       # lit les angles depuis un fichier .plt
    ReadWeight,                    # lit un poids depuis weights.txt
    WriteMapIMAGIC,                # ecrit la carte 3D au format IMAGIC
    WriteImageIMAGIC               # ecrit une image de reprojection IMAGIC
)

from bkpr_analysis import (
    AnalyseConfig,       # complete pcfg a partir des noms de fichiers
    GrabAllResources,    # alloue memoire, ouvre fichiers
    ClearProgramConfig,  # ferme fichiers, libere ressources
    PrintProgramConfig   # affiche la configuration sur stdout
)

from bkpr_weighing import ComputeWeights   # calcule les poids de Voronoi

from bkpr_backprojection import (
    CreateFilter,                       # construit le filtre de Hamming
    ComputeSymmetry,                    # calcule les matrices de symetrie
    PerformImageFiltration,             # ponderation + FFT + filtre + IFFT
    PerformBackprojectionUsingSymmetry, # retroprojetion dans la carte 3D
    Symmetrize,                         # complete la carte par symetrie
    ReadImage,                          # lit une image IMAGIC
    WriteMapFile                        # normalise et ecrit la carte 3D
)


# =============================================================================
# Fonctions utilitaires
# =============================================================================

def PerformReprojection(pcfg, num):
    """
    Calcule la reprojection de la carte 3D selon l'orientation de l'image num.
    Equivalent C++ PerformReprojection dans BKPR.cpp.

    POURQUOI ?
    La reprojection permet de valider la reconstruction : on compare
    chaque image originale avec la projection de la carte 3D selon
    le meme angle. Un petit ecart indique une bonne reconstruction.

    STATUT : fonctionnalite presentee dans le C++ mais non implementee
    en detail dans cette version Python. La structure est en place.

    Entrees : pcfg (ProgramConfig), num (int) — numero de l'image
    Sortie  : aucune
    Effet   : remplit pcfg.reprojection
    """
    pass   # A implementer : projection de pcfg.map selon pcfg.angles


def ComputeError3d(pcfg, num):
    """
    Calcule l'erreur quadratique entre l'image originale et la reprojection.
    Equivalent C++ ComputeError3d dans BKPR.cpp.

    POURQUOI ?
    Mesure la qualite de la reconstruction : error_3d = sum((img - reproj)^2).
    Stocke dans l'en-tete IMAGIC de la reprojection (champ err3D).

    Entrees : pcfg (ProgramConfig), num (int)
    Sortie  : aucune
    Effet   : remplit pcfg.error_3d
    """
    pcfg.error_3d = 0.0   # placeholder


def ReadDFFConfig(pcfg, filename):
    """
    Lit le fichier de configuration BKPR au format .dff.
    Le format .dff est le format natif de BKPR (key = value).

    POURQUOI ?
    Le C++ lit les parametres depuis un fichier .dff. Cette fonction
    parse ce fichier et remplit pcfg avec les valeurs trouvees.

    FORMAT .dff (exemple) :
        SYMMETRY                   = ICOSAHEDRAL
        HAMMING_FUNCTION           = LINEAR
        HAMMING_WINDOW_FACTOR      = 7.500000e-01
        INPUT_PROJECTIONS_FILE     = run_ct24_subset
        READ_ANGLES_FROM_HEADER    = YES
        COMPUTE_WEIGHTS            = YES
        OUTPUT_WEIGHTS_FILE        = weights.txt

    Entrees : pcfg (ProgramConfig), filename (str) — chemin du fichier .dff
    Sortie  : bool — True si succes, False si fichier introuvable
    Effet   : remplit les champs de pcfg
    """
    try:
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):   # ignorer commentaires
                    continue
                if '=' not in line:
                    continue
                key, _, val = line.partition('=')
                key = key.strip().upper()
                val = val.strip()

                # Correspondance cle -> champ de pcfg
                if key == 'SYMMETRY':
                    pcfg.sym_name = val
                elif key == 'HAMMING_FUNCTION':
                    pcfg.hf_name = val
                elif key == 'HAMMING_WINDOW_FACTOR':
                    pcfg.hwf = float(val)
                elif key == 'INPUT_PROJECTIONS_FILE':
                    pcfg.img_fname = val
                elif key == 'READ_ANGLES_FROM_HEADER':
                    # YES = lire depuis le header IMAGIC
                    pcfg.header_angles = (val.upper() == 'YES')
                elif key == 'ANGLES_FILE_NAME':
                    pcfg.plt_fname = val
                elif key == 'OUTPUT_RECONSTRUCTION_FILE':
                    if val.upper() != 'NO':
                        pcfg.map_fname = val
                elif key == 'COMPUTE_WEIGHTS':
                    pcfg.compute_weights = (val.upper() == 'YES')
                elif key == 'OUTPUT_WEIGHTS_FILE':
                    pcfg.weights_fname = val
                elif key == 'COMPUTE_REPROJECTIONS':
                    pcfg.reprojections = (val.upper() == 'YES')
                elif key == 'OUTPUT_REPROJECTIONS_FILE':
                    pcfg.prj_fname = val
        return True
    except FileNotFoundError:
        print(f"***ERROR*** Fichier de configuration introuvable : {filename}")
        return False


# =============================================================================
# Fonction principale
# =============================================================================

def main():
    """
    Point d'entree du programme BKPR.
    Equivalent C++ main() dans BKPR.cpp.

    POURQUOI CETTE FONCTION ?
    En C++, main() est le point d'entree obligatoire. En Python, le
    bloc `if __name__ == "__main__"` appelle main() qui reproduit
    exactement la structure du C++ :
    1. Afficher le bandeau de bienvenue
    2. Lire les arguments de la ligne de commande
    3. Executer le pipeline complet
    4. Afficher le temps d'execution
    5. Retourner ClearProgramConfig (nettoyage)

    ARGUMENTS DE LA LIGNE DE COMMANDE :
        bkpr_main.py <config.dff>  — reconstruction complete
        bkpr_main.py --help        — afficher l'aide

    Retour : int — 0 si succes, 1 si erreur (code de retour du processus)
    """

    # --- Bandeau de bienvenue (identique au C++) ---
    print("\n")
    print(" " + "="*50)
    print("    BKPR ( Python version ) welcomes you")
    print(" " + "="*50)
    print("\n")

    # Creer la configuration avec les valeurs par defaut
    pcfg = ProgramConfig()

    # --- Lecture des arguments de la ligne de commande ---
    if len(sys.argv) < 2:
        # Aucun argument : afficher l'aide
        print("Usage: python bkpr_main.py <config.dff>")
        print()
        print("Fichier .dff — parametres reconnus :")
        print("  SYMMETRY                = C1 | Cn | Dn | T | O | I")
        print("  HAMMING_FUNCTION        = HAMMING | LINEAR")
        print("  HAMMING_WINDOW_FACTOR   = 0.0 .. 1.0")
        print("  INPUT_PROJECTIONS_FILE  = nom_sans_extension")
        print("  READ_ANGLES_FROM_HEADER = YES | NO")
        print("  ANGLES_FILE_NAME        = nom_sans_extension")
        print("  COMPUTE_WEIGHTS         = YES | NO")
        print("  OUTPUT_WEIGHTS_FILE     = weights.txt")
        print("  COMPUTE_REPROJECTIONS   = YES | NO")
        return 0

    # Lire le fichier de configuration .dff
    config_file = sys.argv[1]
    if not ReadDFFConfig(pcfg, config_file):
        return 1   # erreur de lecture de la configuration

    # Demarrer le chronometre
    begin_time = time.time()

    # --- Etape 1 : Analyser et completer la configuration ---
    # Calcule : noms de fichiers, dimensions, symetrie, n_asym_units, etc.
    if not AnalyseConfig(pcfg):
        return ClearProgramConfig(pcfg)

    # Afficher la configuration sur stdout
    print("\n")
    PrintProgramConfig(pcfg)
    print("\n")

    # --- Etape 2 : Calcul des poids de Voronoi (optionnel) ---
    # Appele uniquement si COMPUTE_WEIGHTS = YES dans le .dff
    # Lit les angles depuis .hed, construit le diagramme de Voronoi spherique,
    # ecrit weights.txt
    if pcfg.compute_weights:
        if not ComputeWeights(pcfg):
            return ClearProgramConfig(pcfg)

    # --- Etape 3 : Allocation des ressources ---
    # Alloue mask, filter, image, map ; ouvre tous les fichiers
    if not GrabAllResources(pcfg):
        return ClearProgramConfig(pcfg)

    # --- Etape 4 : Construire le filtre de Hamming ---
    # Remplit pcfg.filter (tableau 2D box_size x box_size)
    CreateFilter(pcfg)

    # --- Etape 5 : Calculer les matrices de symetrie ---
    # Remplit pcfg.sym_matrices (n_asym_units matrices 3x3)
    ComputeSymmetry(pcfg)

    # --- Etape 6 : Boucle principale sur les N images ---
    # Pour chaque image : lire + filtrer + retroprojecter
    for i in range(pcfg.n_img):

        # Lire l'image i : en-tete, angles, poids, pixels
        if not ReadImage(pcfg, i):
            return ClearProgramConfig(pcfg)

        # Ponderation + FFT + filtre Hamming + IFFT
        PerformImageFiltration(pcfg, i)

        # Retroprojetion dans la carte 3D (avec toutes les symetries)
        PerformBackprojectionUsingSymmetry(pcfg, i)

    print("\n")

    # --- Etape 7 : Symetriser et ecrire la carte 3D ---
    # Symmetrize : complete la carte si map_part=4 (symetries hautes)
    Symmetrize(pcfg)

    # WriteMapFile : normalise par 4*Pi ou n_img, ecrit .hed + .img
    if not WriteMapFile(pcfg):
        return ClearProgramConfig(pcfg)

    # La reconstruction est terminee avec succes
    pcfg.reconstruction_done = True

    # --- Etape 8 : Reprojections (optionnel, si demandees) ---
    # Calcule les projections de la carte 3D et les compare aux images originales
    if pcfg.reprojections:
        # Revenir au debut des fichiers pour relire les images
        pcfg.img_hed.seek(0)      # rembobiner le fichier .hed
        pcfg.img_img.seek(0)      # rembobiner le fichier .img
        if pcfg.plt:
            pcfg.plt.seek(0)      # rembobiner le fichier .plt
        if pcfg.weights_file:
            pcfg.weights_file.seek(0)   # rembobiner le fichier poids

        for i in range(pcfg.n_img):
            if not ReadImage(pcfg, i):
                return ClearProgramConfig(pcfg)

            # Calculer la reprojection de la carte selon cet angle
            PerformReprojection(pcfg, i)

            # Calculer l'ecart entre image originale et reprojection
            ComputeError3d(pcfg, i)

            # Ecrire la reprojection dans le fichier de sortie
            WriteImageIMAGIC(
                pcfg.prj_hed, pcfg.prj_img,
                pcfg.reprojection, pcfg.angles,
                pcfg.img_n_pixels,
                pcfg.img_sx, pcfg.img_sy,
                pcfg.pad_sx, pcfg.pad_sy,
                pcfg.box_size, pcfg.error_3d
            )

    pcfg.reprojections_done = True   # toutes les reprojections terminees

    print("\n")

    # --- Afficher le temps d'execution total ---
    end_time = time.time()
    delta = int(end_time - begin_time)
    hours   = delta // 3600          # heures
    minutes = (delta % 3600) // 60   # minutes
    seconds = delta % 60             # secondes

    print(f"\n Total execution time:"
          f" {hours:3d} hours {minutes:3d} minutes and {seconds:3d} seconds.\n\n")

    # Fermer les fichiers et liberer les ressources
    return ClearProgramConfig(pcfg)


# =============================================================================
# Point d'entree Python
# =============================================================================

# En C++, le point d'entree est main(int argc, char* argv[]).
# En Python, le bloc if __name__ == "__main__" joue le meme role.
# sys.exit() transmet le code de retour de main() au systeme d'exploitation.
if __name__ == "__main__":
    sys.exit(main())

# EOF
