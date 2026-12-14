module ScratchML

using Random, Statistics
using DataFrames
import StatsAPI
import StatsAPI: fit!, predict

# Fonctions exportées
export distance, init_flags, init_flagsbis, assigned, repo
export InitAlea, InitChoice, KMeansModel, AbstractModel
export logvrai, gradient, ajout_col_1, sigm, LogReg
export Arbre, Feuille, Noeud
export gini, best_split, construire_arbre, entropie, predire
export best_splitO, construire_arbreO
export meilleure_colonne, meilleure_colonneO, prediction_majoritaire
export fit!, predict

abstract type AbstractModel end

# Inclusion des fichiers
include("logreg.jl")
include("kmean.jl")
include("ArbreDecision.jl")

end
