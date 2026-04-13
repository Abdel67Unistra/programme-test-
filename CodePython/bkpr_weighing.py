"""
=============================================================================
bkpr_weighing.py
=============================================================================
Traduction Python exacte de BKPR_Weighing.cpp — Igor M. Orlov (IGBMC)
Référence : Orlov & Klaholz, AIMS Biophysics 13(1):111-130 (2026)
Auteur    : Cheriet Abdelmalek — M1 Stats UFR Strasbourg / Stage IGBMC

OBJECTIF DU MODULE
------------------
Ce module calcule les poids de Voronoï w_k pour N projections cryo-EM.
Les N images 2D d'une protéine ne sont pas prises sous des angles uniformes.
Sans correction, la reconstruction 3D est biaisée vers les directions
sur-représentées. La pondération de Voronoï corrige ce biais :

    w_k = Aire(V_k) / (4π / N),    sum(w_k) = N

où V_k est la cellule de Voronoï de la direction de projection n_k ∈ S².

PIPELINE (ordre identique au C++)
----------------------------------
    Entrée  : fichier .hed (angles d'Euler) ou .plt (angles en colonnes)
    Sortie  : fichier weights.txt (alpha beta gamma weight pour chaque image)

    1. Lire les N angles  →  N points sur S² (rayon 100 000)
    2. Ajouter N antipodes  (symétrie de Friedel)  →  2N points
    3. Détecter les doublons (même (β,γ))
    4. Construire l'enveloppe convexe 3D incrémentale
       (≡ triangulation de Delaunay sphérique, par le théorème T1)
    5. Extraire les sommets de Voronoï (normales normalisées des faces, T2)
    6. Accumuler les aires par la formule de Girard (T3)
    7. Écrire le fichier de poids

THÉORÈMES MOBILISÉS
-------------------
    T1  Équivalence enveloppe convexe 3D ↔ triangulation de Delaunay sphérique
    T2  Dualité Delaunay / Voronoï : sommet Voronoï = normale normalisée
    T3  Formule de Girard : Aire(T) = A₁ + A₂ + A₃ − π
    T4  Volume signé du tétraèdre = critère d'orientation + visibilité
    T5  Symétrie de Friedel : P(n) = P(−n)  →  ajouter les antipodes
    T6  Direction de projection indépendante de γ (angle psi)
"""

import math
from bkpr_header import Pi, D2R
from bkpr_imagic_io import GetNumberOfBoxesIMAGIC, ImageHeaderIMAGIC


# =============================================================================
# STRUCTURES DE DONNÉES
# Traductions directes des struct C++ de BKPR_Weighing.cpp
# =============================================================================

class Point:
    """
    Représente une direction de projection sur la sphère S².
    Traduction de struct Point dans BKPR_Weighing.cpp.

    POURQUOI CETTE STRUCTURE ?
    Chaque particule cryo-EM est photographiée selon une orientation définie
    par les angles d'Euler (α, β, γ). Ces angles définissent un vecteur
    unitaire n_k ∈ S², la direction de projection.

    COORDONNÉES 3D :
    Selon la convention IMAGIC (théorème T6) :
        x3 = sin(β) · cos(γ) · 100 000
        y3 = sin(β) · sin(γ) · 100 000
        z3 = cos(β)           · 100 000

    RAYON 100 000 :
    Les coordonnées sont multipliées par 100 000 pour la précision numérique.
    Deux angles distincts produisent des coordonnées différentes d'au moins
    ~10⁻¹⁰ ≫ ε_machine, rendant les comparaisons exactes fiables.

    CHAMPS
    ------
    alpha, beta, gamma : float  — angles d'Euler en degrés
    x3, y3, z3        : float  — coordonnées sur sphère rayon 100 000
    weight            : float  — aire de la cellule de Voronoï accumulée
    mass              : int    — multiplicité (doublons, théorème T5)
    parent            : Point  — représentant du groupe si doublon, sinon None
    next              : Point  — liste chaînée des points uniques
    closed            : int    — 0 = non traité, 2 = déjà dans l'enveloppe
    """
    def __init__(self):
        self.alpha  = 0.0
        self.beta   = 0.0
        self.gamma  = 0.0
        self.x3     = 0.0
        self.y3     = 0.0
        self.z3     = 0.0
        self.weight = 0.0
        self.mass   = 1
        self.parent = None
        self.next   = None
        self.closed = 0


class Rib:
    """
    Représente une arête de l'enveloppe convexe en cours de construction.
    Traduction de struct Rib dans BKPR_Weighing.cpp.

    POURQUOI CETTE STRUCTURE ?
    L'algorithme incrémental maintient le polyèdre convexe via ses arêtes.
    Chaque arête est partagée par exactement deux faces triangulaires.
    Pendant la construction, une arête peut être «ouverte» (open=True) :
    elle ne borde qu'une seule face — c'est une arête d'horizon.

    RÔLE DANS L'ALGORITHME :
    Quand on ajoute un nouveau point p :
    - Les faces visibles sont supprimées → leurs arêtes deviennent «ouvertes»
    - Pour chaque arête ouverte, on crée un nouveau triangle (p, a, b)
    - L'orientation correcte est déterminée par facet_right == None

    DUALITÉ VORONOÏ (T2) :
    Une arête finale (start, end) de l'enveloppe de Delaunay correspond à
    une arête du diagramme de Voronoï, entre les sommets v1 et v2 qui sont
    les centres (cx,cy,cz) des deux faces adjacentes.

    CHAMPS
    ------
    start, end         : Point  — les deux extrémités de l'arête
    facet_left,right   : Facet  — les deux faces adjacentes
    open               : bool   — True si une seule face connue (arête horizon)
    left_toKill,right  : bool   — la face gauche/droite doit être supprimée
    next_empty         : Rib    — liste chaînée du pool libre
    prev_full,next_full: Rib    — liste doublement chaînée des arêtes actives
    """
    def __init__(self):
        self.start        = None
        self.end          = None
        self.facet_left   = None
        self.facet_right  = None
        self.open         = True
        self.left_toKill  = False
        self.right_toKill = False
        self.next_empty   = None
        self.prev_full    = None
        self.next_full    = None


class Facet:
    """
    Représente un triangle de l'enveloppe convexe.
    Traduction de struct Facet dans BKPR_Weighing.cpp.

    POURQUOI CETTE STRUCTURE ?
    L'enveloppe convexe de N points sur S² est un polyèdre dont les faces
    sont des triangles. Par le théorème T1, ces faces forment exactement
    la triangulation de Delaunay sphérique.

    ÉQUATION DU PLAN (champs A, B, C, D) :
    Pour un triangle (p1, p2, p3), la normale au plan est calculée par
    le produit vectoriel des arêtes :
        (A, B, C) = (p2 - p1) × (p3 - p1)
        D         = p1 · (A, B, C)
    Le plan du triangle est : A·x + B·y + C·z = D

    SOMMET DE VORONOÏ (cx, cy, cz) — THÉORÈME T2 :
    La normale normalisée (A,B,C)/‖(A,B,C)‖ est le centre du cercle
    circoncrit sphérique C = Π ∩ S². C'est le sommet de Voronoï dual
    de ce triangle. Trois lignes de calcul remplacent tout un algorithme
    de géométrie sphérique spécialisé.

    CHAMPS
    ------
    p1, p2, p3         : Point  — les trois sommets
    r1, r2, r3         : Rib    — les trois arêtes
    A, B, C            : float  — composantes de la normale (non normalisée)
    D                  : float  — constante du plan : A·x + B·y + C·z = D
    N                  : float  — norme ‖(A,B,C)‖
    cx, cy, cz         : float  — sommet de Voronoï = (A,B,C)/N ∈ S²
    cR                 : float  — rayon² du cercle circoncrit sphérique
    toKill             : bool   — cette face doit être supprimée
    """
    def __init__(self):
        self.p1 = self.p2 = self.p3 = None
        self.r1 = self.r2 = self.r3 = None
        self.A = self.B = self.C = self.D = self.N = 0.0
        self.cx = self.cy = self.cz = self.cR = 0.0
        self.toKill     = False
        self.next_empty = None
        self.prev_full  = None
        self.next_full  = None


class VoronoiEdge:
    """
    Représente une arête du diagramme de Voronoï.
    Traduction de struct VoronoiEdge dans BKPR_Weighing.cpp.

    POURQUOI CETTE STRUCTURE ?
    Par la dualité Delaunay/Voronoï (T2) :
    - Chaque arête (start, end) de la triangulation de Delaunay correspond
      à une arête du diagramme de Voronoï.
    - Les sommets v1 et v2 de cette arête Voronoï sont les centres circonscrits
      (cx,cy,cz) des deux faces de Delaunay adjacentes à (start, end).

    CALCUL DE L'AIRE (T3) :
    Pour accumuler l'aire de la cellule de g1 :
        g1.weight += Aire(g1, v1, v2)   (triangle sphérique, formule de Girard)
    Pour la cellule de g2 :
        g2.weight += Aire(g2, v1, v2)

    CHAMPS
    ------
    v1_x3,y3,z3  : float  — 1er sommet Voronoï (cx,cy,cz de facet_left)
    v2_x3,y3,z3  : float  — 2ème sommet Voronoï (cx,cy,cz de facet_right)
    g1, g2       : Point  — générateurs (= start et end de l'arête Delaunay)
    """
    def __init__(self):
        self.v1_x3 = self.v1_y3 = self.v1_z3 = 0.0
        self.v2_x3 = self.v2_y3 = self.v2_z3 = 0.0
        self.g1 = None
        self.g2 = None


# =============================================================================
# VARIABLES GLOBALES
# Équivalentes aux variables globales de BKPR_Weighing.cpp
# =============================================================================

points = []
ribs   = []
facets = []
edges  = []

first_full_rib    = last_full_rib   = None
first_empty_rib   = last_empty_rib  = None
first_full_facet  = last_full_facet = None
first_empty_facet = last_empty_facet = None

n_original_points = n_points = n_facets = n_ribs = n_edges = 0


# =============================================================================
# LECTURE DES ANGLES
# =============================================================================

def ReadAllAnglesFromHED(file_name, n_orig):
    """
    Lit les angles d'Euler depuis un fichier d'en-tête IMAGIC (.hed).
    Traduction de ReadAllAnglesFromHED dans BKPR_Weighing.cpp, lignes 143–196.

    POURQUOI CETTE FONCTION ?
    Le fichier .hed est le format natif IMAGIC pour les méta-données cryo-EM.
    Chaque image de particule a un en-tête de 1024 octets contenant
    ses angles d'Euler (α, β, γ).

    THÉORÈME T6 — Direction de projection :
    Seuls β (tilt) et γ (azimut) déterminent la direction n_k :
        n_k = (sin β · cos γ,  sin β · sin γ,  cos β)
    L'angle α (psi) ne joue aucun rôle dans le Voronoï.
    Les coordonnées sont multipliées par 100 000 pour la précision.

    THÉORÈME T5 — Symétrie de Friedel :
    P(n) = P(−n) : projeter selon n ou −n donne la même image.
    On ajoute donc l'antipode de chaque direction. L'antipode de
    (β, γ) est (180−β, γ±180°). Algébriquement : −point.

    PARAMÈTRES
    ----------
    file_name : str  — chemin vers le fichier .hed
    n_orig    : int  — nombre de particules (images) à lire

    SORTIE
    ------
    Remplit les champs de points[0..n_orig-1] (originaux)
    et de points[n_orig..2*n_orig-1] (antipodes).
    Marque les doublons via le champ parent.
    """
    global points
    with open(file_name, "rb") as hed_file:
        for i in range(n_orig):
            data = hed_file.read(ImageHeaderIMAGIC.SIZE)
            if len(data) < ImageHeaderIMAGIC.SIZE:
                break
            ih = ImageHeaderIMAGIC.unpack(data)

            # --- Point original ---
            points[i].alpha  = ih.alpha
            points[i].beta   = ih.beta
            points[i].gamma  = ih.gamma
            points[i].mass   = 1
            points[i].weight = 0.0
            points[i].parent = None
            points[i].next   = None
            points[i].closed = 0
            # n_k = (sin β cos γ, sin β sin γ, cos β) × 100 000
            points[i].x3 = math.sin(D2R(ih.beta)) * math.cos(D2R(ih.gamma)) * 100000
            points[i].y3 = math.sin(D2R(ih.beta)) * math.sin(D2R(ih.gamma)) * 100000
            points[i].z3 = math.cos(D2R(ih.beta)) * 100000

            # --- Antipode : β → 180−β,  γ → γ ± 180° (T5) ---
            ba = 180.0 - ih.beta
            ga = (ih.gamma - 180.0) if ih.gamma >= 0 else (ih.gamma + 180.0)

            points[n_orig+i].alpha  = ih.alpha
            points[n_orig+i].beta   = ba
            points[n_orig+i].gamma  = ga
            points[n_orig+i].mass   = 1
            points[n_orig+i].weight = 0.0
            points[n_orig+i].parent = None
            points[n_orig+i].next   = None
            points[n_orig+i].closed = 0
            points[n_orig+i].x3 = math.sin(D2R(ba)) * math.cos(D2R(ga)) * 100000
            points[n_orig+i].y3 = math.sin(D2R(ba)) * math.sin(D2R(ga)) * 100000
            points[n_orig+i].z3 = math.cos(D2R(ba)) * 100000

            # --- Détection des doublons (comparaison exacte, comme le C++) ---
            # Si deux particules ont exactement le même (β, γ), elles partagent
            # la même direction n_k et donc la même cellule de Voronoï.
            for j in range(i):
                if (points[j].parent is None
                        and points[i].beta  == points[j].beta
                        and points[i].gamma == points[j].gamma):
                    points[j].mass += 1
                    points[i].parent = points[j]
                    points[j+n_orig].mass  += 1
                    points[j+n_orig].parent = points[j+n_orig]
                    break


def ReadAllAnglesFromPLT(file_name, n_orig):
    """
    Lit les angles depuis un fichier PLT (format texte 3 colonnes).
    Traduction de ReadAllAnglesFromPLT dans BKPR_Weighing.cpp, lignes 198–243.

    POURQUOI CETTE FONCTION ?
    Alternative au format IMAGIC .hed. Même logique mathématique que
    ReadAllAnglesFromHED, mais la source des angles est différente :
    un fichier texte avec α β γ sur chaque ligne.

    PARAMÈTRES
    ----------
    file_name : str  — chemin vers le fichier .plt
    n_orig    : int  — nombre de particules à lire

    SORTIE
    ------
    Identique à ReadAllAnglesFromHED.
    """
    global points
    with open(file_name, "r") as plt_file:
        for i in range(n_orig):
            alpha = beta = gamma = None
            while True:
                line = plt_file.readline()
                if not line:
                    break
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        alpha = float(parts[0])
                        beta  = float(parts[1])
                        gamma = float(parts[2])
                        break
                    except ValueError:
                        continue
            if alpha is None:
                continue

            points[i].alpha  = alpha
            points[i].beta   = beta
            points[i].gamma  = gamma
            points[i].mass   = 1
            points[i].weight = 0.0
            points[i].parent = None
            points[i].next   = None
            points[i].closed = 0
            points[i].x3 = math.sin(D2R(beta)) * math.cos(D2R(gamma)) * 100000
            points[i].y3 = math.sin(D2R(beta)) * math.sin(D2R(gamma)) * 100000
            points[i].z3 = math.cos(D2R(beta)) * 100000

            ba = 180.0 - beta
            ga = (gamma - 180.0) if gamma >= 0 else (gamma + 180.0)

            points[n_orig+i].alpha  = alpha
            points[n_orig+i].beta   = ba
            points[n_orig+i].gamma  = ga
            points[n_orig+i].mass   = 1
            points[n_orig+i].weight = 0.0
            points[n_orig+i].parent = None
            points[n_orig+i].next   = None
            points[n_orig+i].closed = 0
            points[n_orig+i].x3 = math.sin(D2R(ba)) * math.cos(D2R(ga)) * 100000
            points[n_orig+i].y3 = math.sin(D2R(ba)) * math.sin(D2R(ga)) * 100000
            points[n_orig+i].z3 = math.cos(D2R(ba)) * 100000

            for j in range(i):
                if (points[j].parent is None
                        and points[i].beta  == points[j].beta
                        and points[i].gamma == points[j].gamma):
                    points[j].mass += 1
                    points[i].parent = points[j]
                    points[j+n_orig].mass  += 1
                    points[j+n_orig].parent = points[j+n_orig]
                    break


# =============================================================================
# GESTION DES ARÊTES ET FACES
# =============================================================================

def RemoveRib(r, f):
    """
    Retire la face f de l'arête r. Si l'arête n'a plus aucune face,
    elle est retirée de la liste active et rendue au pool libre.
    Traduction de RemoveRib dans BKPR_Weighing.cpp, lignes 476–501.

    POURQUOI CETTE FONCTION ?
    Quand une face est supprimée de l'enveloppe convexe (parce qu'un
    nouveau point p la rend visible), ses trois arêtes perdent une de leurs
    deux faces. Si une arête n'a plus qu'une face, elle devient «ouverte»
    (arête d'horizon). Si elle n'a plus aucune face, elle est complètement
    retirée et rendue au pool.

    PARAMÈTRES
    ----------
    r : Rib    — arête à mettre à jour
    f : Facet  — face qui vient d'être supprimée

    SORTIE
    ------
    Modifie r.facet_left ou r.facet_right (→ None).
    Si les deux valent None : retire r des listes chaînées actives.
    """
    global first_full_rib, last_full_rib, last_empty_rib

    if r.facet_left is f:
        r.facet_left = None
        r.open = True
    if r.facet_right is f:
        r.facet_right = None
        r.open = True

    if r.facet_left is None and r.facet_right is None:
        if r.prev_full is not None:
            r.prev_full.next_full = r.next_full
        else:
            first_full_rib = r.next_full
        if r.next_full is not None:
            r.next_full.prev_full = r.prev_full
        else:
            last_full_rib = r.prev_full
        last_empty_rib.next_empty = r
        last_empty_rib = r
        last_empty_rib.next_empty = None


def RemoveFacet(f):
    """
    Supprime une face de l'enveloppe convexe et met à jour ses arêtes.
    Traduction de RemoveFacet dans BKPR_Weighing.cpp, lignes 503–524.

    POURQUOI CETTE FONCTION ?
    Une face est supprimée lorsqu'elle est «visible» depuis le nouveau
    point p (c'est-à-dire que p est dans H⁺ par rapport au plan de la face,
    cf. théorème T1). La supprimer expose ses arêtes comme horizon potentiel.

    PARAMÈTRES
    ----------
    f : Facet  — face à supprimer

    SORTIE
    ------
    Retire f des listes chaînées actives.
    Met à jour les trois arêtes r1, r2, r3 via RemoveRib.
    Rend f au pool libre.
    """
    global first_full_facet, last_full_facet, last_empty_facet

    RemoveRib(f.r1, f)
    RemoveRib(f.r2, f)
    RemoveRib(f.r3, f)

    if f.prev_full is not None:
        f.prev_full.next_full = f.next_full
    else:
        first_full_facet = f.next_full
    if f.next_full is not None:
        f.next_full.prev_full = f.prev_full
    else:
        last_full_facet = f.prev_full

    last_empty_facet.next_empty = f
    last_empty_facet = f
    last_empty_facet.next_empty = None
    f.toKill = False


def MakeRib(p1, p2, pfacet):
    """
    Crée ou réutilise une arête entre p1 et p2, associée à pfacet.
    Traduction de MakeRib dans BKPR_Weighing.cpp, lignes 526–566.

    POURQUOI CETTE FONCTION ?
    Chaque arête de l'enveloppe convexe est partagée par exactement
    deux faces. Quand on crée une nouvelle face (p1, p2, p3), on appelle
    MakeRib trois fois :
    - MakeRib(p1, p2, f) : si l'arête (p1,p2) existe déjà, on complète
      sa deuxième face. Sinon, on crée une nouvelle arête «ouverte».

    CAS 1 — Arête existante (p1, p2) :
        → facet_left ← pfacet, open ← False
    CAS 2 — Arête existante (p2, p1) (sens inverse) :
        → facet_right ← pfacet, open ← False
    CAS 3 — Arête inexistante :
        → Nouvelle arête : facet_left = pfacet, facet_right = None, open = True

    PARAMÈTRES
    ----------
    p1, p2  : Point  — extrémités de l'arête
    pfacet  : Facet  — face qui utilise cette arête

    RETOUR
    ------
    Rib  — l'arête créée ou réutilisée
    """
    global first_full_rib, first_empty_rib, last_full_rib

    r = first_full_rib
    while r is not None:
        if r.start is p1 and r.end is p2:
            r.facet_left = pfacet
            r.open = False
            return r
        elif r.start is p2 and r.end is p1:
            r.facet_right = pfacet
            r.open = False
            return r
        r = r.next_full

    r = first_empty_rib
    r.start       = p1
    r.end         = p2
    r.facet_left  = pfacet
    r.facet_right = None
    r.open        = True

    first_empty_rib = first_empty_rib.next_empty

    r.prev_full = last_full_rib
    r.next_full = None
    if last_full_rib is not None:
        last_full_rib.next_full = r
    last_full_rib = r
    if first_full_rib is None:
        first_full_rib = last_full_rib

    return r


def MakeFacet_pts(p1, p2, p3, temp=False):
    """
    Crée un triangle (p1, p2, p3) de l'enveloppe convexe.
    Traduction de MakeFacet(Point*, Point*, Point*, bool) dans
    BKPR_Weighing.cpp, lignes 568–634.

    POURQUOI CETTE FONCTION ?
    Cette fonction fait deux choses essentielles :

    1. PLAN DU TRIANGLE (théorème T4 — volume signé) :
       La normale au plan est le produit vectoriel des arêtes :
           (A, B, C) = (p2 − p1) × (p3 − p1)
           D = p1 · (A, B, C)
       Le signe de A·x + B·y + C·z − D pour un point x détermine de
       quel côté du plan il se trouve (base du test IsVisible).

    2. SOMMET DE VORONOÏ (théorème T2 — dualité Delaunay/Voronoï) :
       La normale normalisée est le centre du cercle circoncrit sphérique :
           (cx, cy, cz) = (A, B, C) / ‖(A, B, C)‖  ∈ S²
       Ce point est équidistant de p1, p2, p3 sur S² → sommet de Voronoï.
       Trois lignes de calcul remplacent un algorithme de géométrie sphérique.

    PARAMÈTRES
    ----------
    p1, p2, p3 : Point  — les trois sommets du triangle
    temp       : bool   — si True, face temporaire (non insérée dans les listes)

    RETOUR
    ------
    Facet  — la face créée avec ses champs A,B,C,D et cx,cy,cz calculés
    """
    global first_empty_facet, last_full_facet, first_full_facet

    f = first_empty_facet if not temp else Facet()

    f.p1 = p1; f.p2 = p2; f.p3 = p3

    if not temp:
        f.r1 = MakeRib(p1, p2, f)
        f.r2 = MakeRib(p2, p3, f)
        f.r3 = MakeRib(p3, p1, f)
    else:
        f.r1 = f.r2 = f.r3 = None

    # Produit vectoriel (p2−p1) × (p3−p1) → normale au plan
    dx1 = p2.x3-p1.x3; dy1 = p2.y3-p1.y3; dz1 = p2.z3-p1.z3
    dx2 = p3.x3-p1.x3; dy2 = p3.y3-p1.y3; dz2 = p3.z3-p1.z3

    f.A = dy1*dz2 - dz1*dy2
    f.B = dz1*dx2 - dx1*dz2
    f.C = dx1*dy2 - dy1*dx2
    f.D = p1.x3*f.A + p1.y3*f.B + p1.z3*f.C

    N = math.sqrt(f.A*f.A + f.B*f.B + f.C*f.C)

    # Sommet de Voronoï = normale normalisée (T2)
    if N > 0:
        f.cx = f.A/N; f.cy = f.B/N; f.cz = f.C/N
    else:
        f.cx = f.cy = f.cz = 0.0

    # Rayon² du cercle circoncrit sphérique
    f.cR = (f.cx-p1.x3)**2 + (f.cy-p1.y3)**2 + (f.cz-p1.z3)**2

    if not temp:
        p1.closed = 2; p2.closed = 2; p3.closed = 2
        first_empty_facet = first_empty_facet.next_empty
        f.prev_full = last_full_facet
        f.next_full = None
        if last_full_facet is not None:
            last_full_facet.next_full = f
        last_full_facet = f
        if first_full_facet is None:
            first_full_facet = last_full_facet

    return f


def MakeInitialFacet(p1, p2, p3, p4):
    """
    Crée une face du tétraèdre initial avec la normale orientée vers l'extérieur.
    Traduction de MakeInitialFacet dans BKPR_Weighing.cpp, lignes 633–650.

    POURQUOI CETTE FONCTION ?
    L'algorithme incrémental exige que toutes les normales pointent vers
    l'extérieur du polyèdre. Pour le tétraèdre initial (4 points p1,p2,p3,p4),
    chaque face a un 4ème point «opposé» qui doit être dans H⁻.

    THÉORÈME T4 — Volume signé du tétraèdre :
        V = (p1−p4) · [(p2−p4) × (p3−p4)]
        V > 0 : p4 dans H⁺ → normale pointe vers p4 (vers l'intérieur)
                            → inverser l'ordre : MakeFacet(p2, p1, p3)
        V ≤ 0 : p4 dans H⁻ → normale pointe loin de p4 (vers l'extérieur)
                            → ordre correct : MakeFacet(p1, p2, p3)

    NOTE : la logique C++ est exactement celle-ci.

    PARAMÈTRES
    ----------
    p1, p2, p3 : Point  — les trois sommets de la face à créer
    p4         : Point  — le 4ème sommet du tétraèdre (opposé à la face)

    RETOUR
    ------
    Facet  — la face créée avec la bonne orientation
    """
    ax=p1.x3-p4.x3; ay=p1.y3-p4.y3; az=p1.z3-p4.z3
    bx=p2.x3-p4.x3; by=p2.y3-p4.y3; bz=p2.z3-p4.z3
    cx=p3.x3-p4.x3; cy=p3.y3-p4.y3; cz=p3.z3-p4.z3

    V = ax*(by*cz-bz*cy) + ay*(bz*cx-bx*cz) + az*(bx*cy-by*cx)

    if V <= 0.0:
        return MakeFacet_pts(p2, p1, p3, False)  # inverser : normale vers extérieur
    else:
        return MakeFacet_pts(p1, p2, p3, False)  # ordre correct


def MakeFacet_rib(r, p):
    """
    Crée une nouvelle face depuis l'arête d'horizon r et le point p.
    Traduction de MakeFacet(Rib*, Point*) dans BKPR_Weighing.cpp, lignes 653–658.

    POURQUOI CETTE FONCTION ?
    Quand on ajoute un point p, les faces visibles sont supprimées. Leurs
    arêtes deviennent «ouvertes» (horizon). Pour chaque arête de l'horizon,
    on crée un nouveau triangle (p, a, b) qui ferme le trou laissé.

    ORIENTATION CORRECTE (bug corrigé) :
    Le C++ utilise la structure Rib pour déterminer l'orientation :
    - r.facet_right is None : la face existante est à GAUCHE
      → nouvelle face à droite : MakeFacet(p, r.end, r.start)   ← ordre INVERSÉ
    - r.facet_right is not None : la face existante est à DROITE
      → nouvelle face à gauche : MakeFacet(p, r.start, r.end)   ← ordre NORMAL

    L'arête sait de quel côté est la face existante. En inversant l'ordre des
    sommets on retourne la normale pour qu'elle pointe vers l'extérieur.

    PARAMÈTRES
    ----------
    r : Rib    — arête d'horizon (open=True)
    p : Point  — nouveau point à connecter

    RETOUR
    ------
    Facet  — la nouvelle face avec la normale correctement orientée
    """
    if r.facet_right is None:
        return MakeFacet_pts(p, r.end, r.start, False)   # facet_left existe → inverser
    else:
        return MakeFacet_pts(p, r.start, r.end, False)   # facet_right existe → normal


def MakeTempFacet(r, p):
    """
    Crée une face temporaire (non insérée dans les listes).
    Traduction de MakeTempFacet dans BKPR_Weighing.cpp, lignes 661–666.

    POURQUOI CETTE FONCTION ?
    Présente dans le C++ pour un mécanisme de correction de cas limites
    (bloc /* ... */ commenté, jamais appelé en pratique).
    Traduite ici pour complétude de la correspondance C++ → Python.

    PARAMÈTRES / RETOUR : identiques à MakeFacet_rib mais temp=True.
    """
    if r.right_toKill:
        return MakeFacet_pts(p, r.end, r.start, True)
    else:
        return MakeFacet_pts(p, r.start, r.end, True)


# =============================================================================
# TEST DE VISIBILITÉ
# =============================================================================

def IsVisible(f, p):
    """
    Teste si le point p est «devant» la face f (côté de la normale extérieure).
    Traduction de IsVisible dans BKPR_Weighing.cpp, lignes 669–687.

    POURQUOI CETTE FONCTION ?
    C'est le test central de l'algorithme incrémental. Quand on ajoute
    un point p, on doit identifier les faces qui ne font plus partie de
    l'enveloppe convexe (parce que p les «voit»).

    MATHÉMATIQUES — THÉORÈME T1 (équivalence et lemme clé) :
    La face f a le plan d'équation A·x + B·y + C·z = D.
    Pour le point p = (px, py, pz) :
        res = A·(px−p1.x) + B·(py−p1.y) + C·(pz−p1.z)
            = A·px + B·py + C·pz − D      (car D = A·p1 + B·p1 + C·p1)
        res > 0 ↔ p ∈ H⁺ ↔ (lemme T1) p ∈ Int(cercle circoncrit)
                ↔ face non Delaunay si p est ajouté → à supprimer

    DOUBLE TEST DE ROBUSTESSE NUMÉRIQUE :
    Le C++ utilise deux tests pour gérer les cas limites (res ≈ 0) :
    1. res > 0.1   (test en virgule flottante)
    2. int(res×1000) > 0  (test entier, plus sensible)
    Si l'un des deux est vrai → face visible.

    PARAMÈTRES
    ----------
    f : Facet  — face à tester
    p : Point  — nouveau point

    RETOUR
    ------
    1.0 si f est visible depuis p (à supprimer), 0.0 sinon
    """
    x = p.x3-f.p1.x3; y = p.y3-f.p1.y3; z = p.z3-f.p1.z3

    res  = f.A*x + f.B*y + f.C*z
    res1 = int(f.A*1000*x + f.B*1000*y + f.C*1000*z)

    if res  > 0.1: return 1.0
    if res1 > 0:   return 1.0
    return 0.0


def MarkFacetToKill(f):
    """
    Marque la face f et ses arêtes pour suppression.
    Traduction de MarkFacetToKill dans BKPR_Weighing.cpp, lignes 690–708.

    POURQUOI CETTE FONCTION ?
    On ne peut pas supprimer une face immédiatement pendant le parcours
    de la liste chaînée (cela invaliderait le pointeur next_full).
    On marque d'abord toutes les faces à supprimer, puis on les supprime
    dans un second parcours (RemoveFacet).

    PARAMÈTRES / SORTIE
    --------------------
    f : Facet  — face à marquer (f.toKill ← True, arêtes marquées)
    """
    f.toKill = True
    if f.r1.facet_left is f: f.r1.left_toKill  = True
    else:                     f.r1.right_toKill = True
    if f.r2.facet_left is f: f.r2.left_toKill  = True
    else:                     f.r2.right_toKill = True
    if f.r3.facet_left is f: f.r3.left_toKill  = True
    else:                     f.r3.right_toKill = True


def MarkFacetToLive(f):
    """
    Démarque la face f (elle reste dans l'enveloppe convexe).
    Traduction de MarkFacetToLive dans BKPR_Weighing.cpp, lignes 710–728.

    POURQUOI CETTE FONCTION ?
    Appelée pour les faces non visibles depuis p, pour s'assurer que
    les drapeaux toKill/left_toKill/right_toKill sont bien réinitialisés.

    PARAMÈTRES / SORTIE
    --------------------
    f : Facet  — face à dé-marquer (f.toKill ← False)
    """
    f.toKill = False
    if f.r1.facet_left is f: f.r1.left_toKill  = False
    else:                     f.r1.right_toKill = False
    if f.r2.facet_left is f: f.r2.left_toKill  = False
    else:                     f.r2.right_toKill = False
    if f.r3.facet_left is f: f.r3.left_toKill  = False
    else:                     f.r3.right_toKill = False


# =============================================================================
# FORMULE DE GIRARD
# =============================================================================

def SphericalTriangleArea(p1, p2, p3):
    """
    Calcule l'aire d'un triangle sphérique par la formule de Girard (1629).
    Traduction de SphericalTriangleArea dans BKPR_Weighing.cpp, lignes 732–767.

    THÉORÈME T3 — FORMULE DE GIRARD :
        Aire(T) = A₁ + A₂ + A₃ − π
    où A₁, A₂, A₃ sont les angles intérieurs du triangle sphérique.

    PREUVE PAR LES FUSEAUX :
    Un fuseau d'angle θ sur S² a une aire 2θ (fraction θ/2π de 4π).
    Les 3 fuseaux des angles A₁, A₂, A₃ couvrent S², le triangle T
    et son antipode T' étant comptés 3 fois chacun :
        2A₁ + 2A₂ + 2A₃ = 4π + 4·Aire(T)
        Aire(T) = A₁ + A₂ + A₃ − π  □

    CALCUL DES ANGLES PAR PRODUITS VECTORIELS :
    La normale au plan (O, pᵢ, pⱼ) est :
        u_ij = pᵢ × pⱼ
    L'angle intérieur A₁ au sommet p₁ est l'angle entre les plans
    (O,p₁,p₂) et (O,p₁,p₃), mesuré à l'intérieur du triangle.
    Comme u₁₂ et u₃₁ pointent en sens opposés à l'intérieur :
        angle entre eux = π − A₁
        cos(π − A₁) = (u₁₂ · u₃₁) / (‖u₁₂‖ · ‖u₃₁‖)
        A₁ = arccos(−cos_calculé)

    STABILITÉ NUMÉRIQUE :
    Clipping dans [−1, 1] avant arccos pour éviter les NaN dus aux
    erreurs d'arrondi en virgule flottante.

    PARAMÈTRES
    ----------
    p1, p2, p3 : objets avec attributs .x3, .y3, .z3

    RETOUR
    ------
    float  — aire du triangle en stéradians, ≥ 0
    """
    u12x = p1.y3*p2.z3 - p1.z3*p2.y3
    u12y = p1.z3*p2.x3 - p1.x3*p2.z3
    u12z = p1.x3*p2.y3 - p1.y3*p2.x3
    l1   = math.sqrt(u12x*u12x + u12y*u12y + u12z*u12z)

    u23x = p2.y3*p3.z3 - p2.z3*p3.y3
    u23y = p2.z3*p3.x3 - p2.x3*p3.z3
    u23z = p2.x3*p3.y3 - p2.y3*p3.x3
    l2   = math.sqrt(u23x*u23x + u23y*u23y + u23z*u23z)

    u31x = p3.y3*p1.z3 - p3.z3*p1.y3
    u31y = p3.z3*p1.x3 - p3.x3*p1.z3
    u31z = p3.x3*p1.y3 - p3.y3*p1.x3
    l3   = math.sqrt(u31x*u31x + u31y*u31y + u31z*u31z)

    if l1 == 0.0 or l2 == 0.0 or l3 == 0.0:
        return 0.0  # triangle dégénéré (deux sommets confondus)

    cosA1 = max(-1., min(1., (u12x*u31x+u12y*u31y+u12z*u31z)/(l1*l3)))
    cosA2 = max(-1., min(1., (u23x*u12x+u23y*u12y+u23z*u12z)/(l2*l1)))
    cosA3 = max(-1., min(1., (u31x*u23x+u31y*u23y+u31z*u23z)/(l3*l2)))

    return math.acos(-cosA1) + math.acos(-cosA2) + math.acos(-cosA3) - Pi


# =============================================================================
# DISTANCE ANGULAIRE
# =============================================================================

def AngDistance(b1, g1, b2, g2):
    """
    Calcule la distance angulaire entre deux directions sphériques.
    Traduction de AngDistance dans BKPR_Weighing.cpp, lignes 135–141.

    FORMULE DU COSINUS SPHÉRIQUE :
        cos(d) = sin(g₂)·sin(g₁) + cos(g₂)·cos(g₁)·cos(b₂−b₁)
    où b₁,b₂ sont les azimuths et g₁,g₂ les élévations (en degrés).

    PARAMÈTRES
    ----------
    b1, g1 : float  — azimuth et élévation de la 1ère direction (degrés)
    b2, g2 : float  — azimuth et élévation de la 2ème direction (degrés)

    RETOUR
    ------
    float  — distance angulaire en radians, dans [0, π]
    """
    res = (math.sin(D2R(g2))*math.sin(D2R(g1))
           + math.cos(D2R(g2))*math.cos(D2R(g1))*math.cos(D2R(b2-b1)))
    res = max(-1.0, min(1.0, res))
    return abs(math.acos(res))


# =============================================================================
# ÉCRITURE DU FICHIER DE POIDS
# =============================================================================

def WriteToFile(name, n_orig, n_asym_units, img_n_pixels):
    """
    Écrit les poids de Voronoï dans le fichier de sortie.
    Traduction de WriteToFile dans BKPR_Weighing.cpp, lignes 438–475.

    POURQUOI CETTE FONCTION ?
    Après le calcul des aires de Voronoï, chaque particule reçoit un poids :
        w_k = Aire(V_k) / mass_k
    où mass_k est la multiplicité (nombre de particules avec le même angle).

    FORMAT DE SORTIE :
        alpha  beta  gamma  weight    ← une ligne par particule
        ...
        4*Pi / n_asym_units = ...     ← valeur de référence
        Total Weight = ...
        MIN  = ...                    ← poids minimal
        MAX  = ...                    ← poids maximal
        AVG  = ...                    ← moyenne des poids
        STDV = ...                    ← écart-type des poids

    STATISTIQUES DES POIDS (descriptives, pas inférentielles) :
        avg  = sum(w_k) / N
        stdv = sqrt((sum(w_k²) − sum(w_k)²/N) / (N−1))
    Ces statistiques permettent de visualiser la dispersion des poids.

    PARAMÈTRES
    ----------
    name          : str  — chemin du fichier de sortie
    n_orig        : int  — nombre de particules originales
    n_asym_units  : int  — nombre d'unités asymétriques de symétrie
    img_n_pixels  : int  — nombre de pixels par image (= N pour normalisation)

    SORTIE
    ------
    Écrit le fichier de poids.
    """
    total = min_w = max_w = wsum = wsum2 = 0.0
    min_w = 1e33; max_w = -1e33
    weights = []

    for i in range(n_orig):
        if points[i].mass > 1:
            w = points[i].weight / points[i].mass
        else:
            w = points[i].weight
        if points[i].parent is not None:
            w = points[i].parent.weight / points[i].parent.mass

        total += w
        if w > max_w: max_w = w
        if w < min_w: min_w = w
        wsum  += w
        wsum2 += w*w
        weights.append(w)

    n = img_n_pixels if img_n_pixels > 0 else 1
    avg  = wsum / n
    stdv = math.sqrt(max(0.0, (wsum2 - wsum*wsum/n) / max(1, n-1)))

    with open(name, "w") as fout:
        for i in range(n_orig):
            fout.write(f"{points[i].alpha:8.3f} {points[i].beta:8.3f} "
                       f"{points[i].gamma:8.3f} {weights[i]:16.10f}\n")
        fout.write("                        \n")
        fout.write(f"   4*Pi / {n_asym_units:3d}   = {4*Pi/n_asym_units:16.8f}\n")
        fout.write(f"   Total Weight = {total:16.8f}\n")
        fout.write("                        \n")
        fout.write(f"   MIN          = {min_w:16.8f}\n")
        fout.write(f"   MAX          = {max_w:16.8f}\n")
        fout.write(f"   AVG          = {avg:16.8f}\n")
        fout.write(f"   STDV         = {stdv:16.8f}\n")


# =============================================================================
# FONCTION PRINCIPALE
# =============================================================================

def ComputeWeights(pcfg):
    """
    Calcule les poids de Voronoï pour toutes les projections cryo-EM.
    Traduction exacte de ComputeWeights() dans BKPR_Weighing.cpp.

    POURQUOI CETTE FONCTION ?
    C'est la fonction principale du module. Elle orchestre tout le pipeline
    de pondération de Voronoï, depuis la lecture des angles jusqu'à
    l'écriture du fichier de poids.

    PIPELINE DÉTAILLÉ :

    Étape 1 — Lecture des angles (T6)
        ReadAllAnglesFromHED ou ReadAllAnglesFromPLT.
        Convertit (β, γ) en coordonnées 3D sur sphère rayon 100 000.

    Étape 2 — Antipodes (T5)
        Double le nombre de points : ajoute l'antipode de chaque direction.
        Nécessaire pour couvrir S² de manière complète.

    Étape 3 — Doublons
        Comparaison exacte de (β, γ). Les doublons partagent la même
        cellule de Voronoï → weight / mass lors de l'attribution finale.

    Étape 4 — Tétraèdre initial
        Cherche les points p1 (β minimal) et p2 (β maximal), puis p3 et p4
        maximisant le volume |V| du tétraèdre. Cela garantit 4 points
        non coplanaires.

    Étape 5 — Boucle incrémentale (T1)
        Pour chaque point p de la liste chaînée :
        a. IsVisible : marquer les faces dans H⁺ (MarkFacetToKill)
        b. RemoveFacet : supprimer les faces marquées
        c. MakeFacet_rib : créer les nouvelles faces depuis l'horizon
        À la fin, l'enveloppe convexe 3D = triangulation de Delaunay sphérique.

    Étape 6 — Extraction Voronoï (T2)
        Chaque arête Rib finale correspond à une arête Voronoï.
        v1 = (cx,cy,cz) de facet_left,  v2 = (cx,cy,cz) de facet_right.

    Étape 7 — Accumulation des aires (T3)
        Pour chaque arête Voronoï (v1, v2) :
            g1.weight += Aire(g1, v1, v2)
            g2.weight += Aire(g2, v1, v2)
        Par la formule de Girard.

    Étape 8 — Écriture
        WriteToFile : weight_k = Aire(V_k) / mass_k.

    PARAMÈTRES
    ----------
    pcfg : ProgramConfig  — configuration complète du programme :
        pcfg.img_hed_fname   : str   chemin fichier .hed
        pcfg.plt_dat_fname   : str   chemin fichier .plt (si pas de header)
        pcfg.header_angles   : bool  True = angles dans le header .hed
        pcfg.n_asym_units    : int   nombre d'unités de symétrie
        pcfg.img_n_pixels    : int   nombre de pixels par image
        pcfg.weights_fname   : str   chemin du fichier de sortie

    RETOUR
    ------
    bool  — True si succès, True avec actual_weighing=False si coplanaires
    EFFETS DE BORD :
        pcfg.actual_weighing ← True (ou False si coplanaires)
        Fichier pcfg.weights_fname créé avec les poids
    """
    global points, ribs, facets, edges
    global first_full_rib, last_full_rib, first_empty_rib, last_empty_rib
    global first_full_facet, last_full_facet, first_empty_facet, last_empty_facet
    global n_original_points, n_points, n_edges

    print(" Computing weights: ", end="", flush=True)

    n_original_points = GetNumberOfBoxesIMAGIC(pcfg.img_hed_fname)

    if n_original_points < 4:
        print("need at least 4 projections.")
        print("\n 3D reconstruction will be done without weighing.\n")
        pcfg.actual_weighing = False
        return True

    # Allocation des pools
    n_alloc = 2 * n_original_points * pcfg.n_asym_units
    points = [Point()       for _ in range(    n_alloc)]
    ribs   = [Rib()         for _ in range(3 * n_alloc)]
    facets = [Facet()       for _ in range(2 * n_alloc)]
    edges  = [VoronoiEdge() for _ in range(3 * n_alloc)]

    if pcfg.header_angles:
        ReadAllAnglesFromHED(pcfg.img_hed_fname, n_original_points)
    else:
        ReadAllAnglesFromPLT(pcfg.plt_dat_fname, n_original_points)

    print("\n  READ - OK")

    n_points = 2 * n_original_points
    print("  SYMMETRY - OK")

    # Liste chaînée des points uniques (parent == None)
    prev = -1
    for i in range(n_points):
        points[i].closed = 0
        if points[i].parent is None:
            if prev != -1: points[prev].next = points[i]
            prev = i
    if prev >= 0: points[prev].next = None

    # Initialisation du pool de Ribs
    first_full_rib  = last_full_rib  = None
    first_empty_rib = ribs[0]
    last_empty_rib  = ribs[3*n_points-1]
    last_empty_rib.next_empty = None
    for i in range(3*n_points-1): ribs[i].next_empty = ribs[i+1]

    # Initialisation du pool de Facets
    first_full_facet  = last_full_facet  = None
    first_empty_facet = facets[0]
    last_empty_facet  = facets[2*n_points-1]
    last_empty_facet.next_empty = None
    for i in range(2*n_points-1): facets[i].next_empty = facets[i+1]

    # Recherche du tétraèdre initial : p1 (β min), p2 (β max), p3, p4 (vol max)
    p1 = p2 = p3 = p4 = None
    beta_min = 180.0; beta_max = 0.0; volume_max = -1.0

    p = points[0]
    while p is not None:
        if p.beta < beta_min: beta_min = p.beta; p1 = p
        if p.beta > beta_max: beta_max = p.beta; p2 = p
        p = p.next

    pi = points[0]
    while pi is not None:
        pj = pi
        while pj is not None:
            ax=p1.x3-pj.x3; ay=p1.y3-pj.y3; az=p1.z3-pj.z3
            bx=p2.x3-pj.x3; by=p2.y3-pj.y3; bz=p2.z3-pj.z3
            cx=pi.x3-pj.x3; cy=pi.y3-pj.y3; cz=pi.z3-pj.z3
            V = abs(ax*(by*cz-bz*cy)+ay*(bz*cx-bx*cz)+az*(bx*cy-by*cx))
            if V >= volume_max: volume_max=V; p3=pi; p4=pj
            pj = pj.next
        pi = pi.next

    if volume_max < 1.0e-16:
        print("it looks like all projections are coplanar.")
        print("\n 3D reconstruction will be done without weighing.\n")
        pcfg.actual_weighing = False
        return True

    print("  COPLANARITY TEST - OK")

    # 4 faces du tétraèdre initial, normales vers l'extérieur (T4)
    MakeInitialFacet(p1, p2, p3, p4)
    MakeInitialFacet(p2, p3, p4, p1)
    MakeInitialFacet(p1, p3, p4, p2)
    MakeInitialFacet(p1, p2, p4, p3)

    print("  INITIAL 4 FACETS - OK")

    # =========================================================================
    # BOUCLE INCRÉMENTALE — Beneath-Beyond algorithm
    # Pour chaque point p : marquer visibles → supprimer → créer nouvelles faces
    # =========================================================================
    p = points[0]
    while p is not None:
        if p.closed == 2: p = p.next; continue

        # Marquer toutes les faces (visibles → toKill, invisibles → toLive)
        f = first_full_facet
        while f is not None:
            if IsVisible(f, p) == 1.0: MarkFacetToKill(f)
            else:                       MarkFacetToLive(f)
            f = f.next_full

        # Supprimer les faces marquées toKill
        f = first_full_facet
        while f is not None:
            nf = f.next_full
            if f.toKill: RemoveFacet(f)
            f = nf

        # Créer les nouvelles faces depuis les arêtes ouvertes (horizon)
        r = first_full_rib
        while r is not None:
            nr = r.next_full
            if r.open: MakeFacet_rib(r, p)
            r = nr

        p = p.next

    # =========================================================================
    # EXTRACTION DU VORONOÏ ET ACCUMULATION DES AIRES
    # =========================================================================
    n_edges = 0
    r = first_full_rib
    while r is not None:
        edges[n_edges].g1 = r.start
        edges[n_edges].g2 = r.end
        if r.facet_left:
            edges[n_edges].v1_x3 = r.facet_left.cx
            edges[n_edges].v1_y3 = r.facet_left.cy
            edges[n_edges].v1_z3 = r.facet_left.cz
        if r.facet_right:
            edges[n_edges].v2_x3 = r.facet_right.cx
            edges[n_edges].v2_y3 = r.facet_right.cy
            edges[n_edges].v2_z3 = r.facet_right.cz
        n_edges += 1
        r = r.next_full

    # Accumuler les aires par la formule de Girard (T3)
    class _P:
        """Point minimal pour SphericalTriangleArea (évite de recréer des Point)."""
        __slots__ = ('x3', 'y3', 'z3')
        def __init__(self, x, y, z): self.x3=x; self.y3=y; self.z3=z

    for i in range(n_edges):
        v1 = _P(edges[i].v1_x3, edges[i].v1_y3, edges[i].v1_z3)
        v2 = _P(edges[i].v2_x3, edges[i].v2_y3, edges[i].v2_z3)
        # Aire du triangle (g1, v1, v2) → cellule de g1
        edges[i].g1.weight += SphericalTriangleArea(edges[i].g1, v1, v2)
        # Aire du triangle (g2, v1, v2) → cellule de g2
        edges[i].g2.weight += SphericalTriangleArea(edges[i].g2, v1, v2)

    print("  MAKE DIAGRAM - OK")

    WriteToFile(pcfg.weights_fname, n_original_points,
                pcfg.n_asym_units, pcfg.img_n_pixels)

    print("  WRITE TO FILE - OK")
    pcfg.actual_weighing = True
    print("O.K.\n")
    return True


# =============================================================================
# FONCTIONS SUPPLÉMENTAIRES (présentes dans le C++ mais non documentées avant)
# =============================================================================

def AddSymmetricalPoint(p, m, pts, n_pts_ref):
    """
    Ajoute un point symétrique de p transformé par la matrice m.
    Traduction de AddSymmmetricalPoint dans BKPR_Weighing.cpp, lignes 246–278.

    POURQUOI CETTE FONCTION ?
    Pour les molécules avec symétrie (C, D, T, O, I), une seule particule
    génère plusieurs directions de projection (ses copies symétriques).
    Cette fonction applique la matrice de rotation m à p pour créer le
    point symétrique et le stocke dans pts.

    PARAMÈTRES
    ----------
    p         : Point       — point à dupliquer
    m         : list[9]     — matrice de rotation 3×3 (stockée ligne par ligne)
    pts       : list[Point] — tableau de points (les nouveaux points y sont ajoutés)
    n_pts_ref : list[int]   — compteur courant [0] (modifié en place)

    SORTIE
    ------
    Remplit pts[n_pts_ref[0]] et incrémente n_pts_ref[0].
    """
    if m[0] == 1.0 and m[4] == 1.0 and m[8] == 1.0:
        return  # matrice identité : rien à faire

    x3 = p.x3*m[0] + p.y3*m[1] + p.z3*m[2]
    y3 = p.x3*m[3] + p.y3*m[4] + p.z3*m[5]
    z3 = p.x3*m[6] + p.y3*m[7] + p.z3*m[8]

    idx = n_pts_ref[0]
    pts[idx].x3 = x3; pts[idx].y3 = y3; pts[idx].z3 = z3
    pts[idx].mass = 1; pts[idx].weight = 0.0
    pts[idx].parent = None; pts[idx].next = None; pts[idx].closed = 0

    for j in range(idx):
        if pts[j].parent is None:
            pts[j].mass += 1
            pts[idx].parent = pts[j]
            break

    n_pts_ref[0] += 1

# EOF
