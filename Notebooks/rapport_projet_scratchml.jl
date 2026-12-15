try; import KaimonSlate; catch; error("This is a Kaimon Slate notebook — running it as plain Julia needs the KaimonSlate runtime in this environment. Add it with `import Pkg; Pkg.add(\"KaimonSlate\")`, or open it in Kaimon Slate."); end; KaimonSlate.standalone!(@__MODULE__; dir=@__DIR__)

#%% md id=titre title
@md"""
# ScratchML.jl : développement d'un package de machine learning en Julia
### Rapport sur l'évolution du projet
<<<<<<< Updated upstream
Erwan PROUST, Messan TOUTOU, Mathéo WELLECAN · Master 1 SSD · 13/12/2026


=======
Erwan PROUST, Messan TOUTOU, Mathéo WELLECAN· Master 1 SSD · Date
>>>>>>> Stashed changes
"""

#%% code id=Packages_pour_les_tests
using ScratchML
using DataFrames
using CSV
using BenchmarkTools
using MLJ

#%% code id=Chargement_du_jeu_de_donnes
df = CSV.read("data/Titanic_propre.csv",DataFrame)

#%% code id=Separation_du_jeu_de_donnees
TARGET = df.Survived
Features = select(df, Not(:Survived))
(X_train, X_test), (y_train, y_test) = partition(
    (Features,TARGET),
    0.8,
    multi=true,
    shuffle=true,
    rng=42
)

#%% md id=Intro
@md"""
## 1. Contexte et objectifs
 
**Objectif du projet**  : L'objectif de ce projet est de coder trois algorithmes de classification de Machine Learning en julia, d'évaluer ces algorithmes sur leurs performances de prédictions et de comparer les performances de prédictions de ces algorithmes à ceux qui sont déjà présents dans MLJ.jl

Les Trois algorithmes qui seront implémentés dans le cadre de ce projet sont : ArbreDecision,K-Means et l'algorithme de régression logistique
 
 
| Livrable | Où le trouver |
|---|---|
| Package Julia utilisable sans modification | dépôt `https://github.com/Skytaine/ScratchML.jl` |
 
**Notre démarche.** Plutôt que de présenter seulement le résultat final, nous décrivons les étapes, les erreurs et ce que nous avons appris en codant.
"""

#%% md id=equipe
@md"""
## 2. Organisation du travail

| Membre | Modèle | Fichiers principaux |
|---|---|---|
| *Erwan PROUST* | K-Means | `src/kmean.jl`, `Exemples/TestKmean.jl` |
| *Messan TOUTOU* | Arbre de décision | `src/ArbreDecision.jl`, `Notebooks/NotebookArbreDecision.jl/TestData.jl` |
| *Mathéo WELLECAN* | Régression logistique | `Exemples/test_log_reg.jl` |

Nous avons travaillé avec Git et GitHub, par branches et pull requests.Chacun des membres du groupe à développé un modèle et à réalisé les tests sur sont modèle

### Chronologie

Extrait de l'historique du dépôt 

| Date | Événement |
|---|---|
| mi-octobre | création de `kmeans.jl` et premières versions du K-Means (PR #2, #5, #8) |
| 20-22 octobre | fusion de la branche de développement, mises à jour de `kmean.jl` (PR #15, #17) |
| 3 novembre | mise à jour du package pour qu'il fonctionne chez tous (PR #20) ; premiers tests de la régression logistique |
| 28 novembre | fin du développement de l'arbre de décision, mesures de performance, début du notebook (PR #27) |
| 30 novembre | nettoyage des données et évaluation de l'arbre (PR #28) |
| décembre | comparaisons, application, rapport |
"""

#%% md id=archi
@md"""
## 3. Architecture du package

**Type abstrait commun.** Tous les modèles sont des types concrets qui héritent de `AbstractModel` et contiennent leurs paramètres et leurs résultats.

**Deux fonctions partagées**, choisies par **multiple dispatch** selon le type du modèle :

| | Supervisé | Non supervisé |
|---|---|---|
| Entraînement | `fit!(model, X, y)` | `fit!(model, X)` |
| Prédiction | `predict(model, X)` | `predict(model, X)` |

K-Means est non supervisé (pas de `y`), l'arbre de décision et la régression logistique sont supervisés. Les noms `fit!` et `predict` sont déclarés **une seule fois** dans le module, puis chaque modèle ajoute ses propres méthodes : c'est ce qui permet à trois personnes de travailler sur des fichiers séparés avec la même interface.

"""

#%% md id=605a5f
@md"""
## 4 - Développement de l'arbre de décision

Dans cette partie , l'objectif est de redévelopper l'algorithme de CART qui sert de base pour faire des prédictions avec l'arbre de décision.

Pour développer cet algortihme ; plusieurs sous algorithmes ont été développés pour alléger l'algortihme l'algorithme de CART final et l'algorithme de prédiction.
Tout d'abord on a commencé par développer la fonction gini et giniG qui sont des fonctions qui serviront après à la création de la fonction inpureteGini qui sert de base pour juger si une séparation de la variable cible à un seuil donné est bonne ou pas . Une séparation à un seuil est donc d'autant plus bonne qu'une autre si et seulement si la valeur de impureteGini est faible. Ensuite on a implémenté la fonction meilleure_colonne qui étant donné une matrice de variable explicative et un vecteur de varibale à expliquer retourne l'indice de la de la meilleure colonne ainsi que le meilleur seuil de subdivision obtenu.
La construction de l'arbre se fait de façon récursive en parcourant les colonnes de la matrice des variables explicatives en choisissant à chaque étape , la meilleure colonne,le meilleur et donc à faire les meilleurs subdivisions pour chaque étapes.
Après la phase développement ; une partie a été consacré à la partie optimisation où les complexités en temps et en mémoire de quelques fonctions ont été améliorés(les tests sur les amélioration se feront dans la prochaine section pour notamment avec la bibliothèque BenchmarkTools).Après cette étapes , des prédictions ont été faites l'abre de décision otpimisée et une analye des performances de prédiction de l'arbre de décision a été faites.Et pour finir une comparaison simple sur les critères d'évaluation de algorithme de classification a été faite avec l'arbre de Décision 
"""

#%% code id=a9add3
println(@btime ScratchML.construire_arbre(Matrix{Float64}(X_train),y_train))
println(@btime ScratchML.construire_arbreO(Matrix{Float64}(X_train),y_train))

#%% md id=a67bf5
@md"""
Après optimisation ; on observe une nette amélioration des performances en temps et en mémoire de de l'algorithme d'entrainnement du modèle(de construction de l'arbre)
"""

#%% code id=7e6f97
Arbre_test = ScratchML.construire_arbreO(Matrix{Float64}(X_train),y_train)

y_pred = ScratchML.predire(Arbre_test,Matrix{Float64}(X_test))

function evaluation_model(y1::AbstractVector,y2::AbstractVector)

    println("ACCURACY-->",Accuracy()(y1,y2))
    println("RECALL-->",TruePositiveRate(levels=[0,1])(y1,y2),)
    println("F1-SCORE-->",FScore(levels=[0,1])(y1,y2))

end

evaluation_model(y_pred,y_test)

#%% md id=0a5097
@md"""
Maintenant que notre modèle cré a été evaluation ; on va passer au test avec le même modèle implé
"""

#%% code id=389d15
using MLJDecisionTreeInterface
modele = DecisionTreeClassifier()
y_train_julia = coerce(y_train, Multiclass)
y_test_julia = coerce(y_test, Multiclass)
mach = machine(modele,X_train,y_train_julia)
ScratchML.fit!(mach)
y_pred_julia = predict_mode(mach, X_test)

evaluation_model(y_pred_julia,y_test)

#%% md id=238930
@md"""
Pour finir le développement de ce premier modèle ; on peut remarquer que les résultats de performances du modèle
"""

#%% md id=km_intro
@md raw"""
## 5. K-Means : de l'idée au code

**Principe.** K-Means regroupe $n$ observations en $k$ groupes en minimisant l'inertie intra-classe $J = \sum_{j}\sum_{x_i \in S_j} \| x_i - c_j \|^2$. L'algorithme de Lloyd [@lloyd1982] alterne l'**affectation** de chaque point au centroïde le plus proche et la **mise à jour** de chaque centroïde par la moyenne de son groupe. $J$ décroît à chaque étape : l'algorithme converge vers un minimum local qui dépend de l'initialisation, d'où k-means++ [@arthur2007].

**Découpage en fonctions** : chaque étape est une fonction courte.

| Fonction | Rôle |
|---|---|
| `distance` | distance euclidienne au carré |
| `init_flags` | centroïdes de départ (une méthode par stratégie) |
| `assigned` | affectation et calcul de l'inertie |
| `mouv` | mise à jour des centroïdes (moyennes) |
| `KMeansModel` | paramètres et résultats |
| `fit!`, `predict` | boucle principale et prédiction |


"""

#%% md id=distance_txt
@md"""
**`distance`** : `sum(abs2, a .- b)`. `a .- b` soustrait terme à terme , `abs2` met au carré, `sum` additionne. On garde le carré : il ne change pas le classement des distances et évite une racine.
"""

#%% code id=distance
function distance(a,b)
    return sum(abs2, a.-b)
end;

#%% md id=types_txt
@md"""
**Types d'initialisation.** `AbstractModel` est une famille ; `InitAlea`, `InitChoice` (k-means++) sont des membres sans champ qui servent uniquement à choisir la méthode de `init_flags`.
"""

#%% code id=types
abstract type AbstractModel end
struct InitAlea     <: AbstractModel end
struct InitChoice   <: AbstractModel end;

#%% md id=init_txt
@md"""
**`init_flags`.** `InitAlea` tire `k` indices distincts (`!(i in flags)` refuse les doublons). `InitChoice` implémente k-means++ : `d2` contient la distance au carré de chaque point au centroïde le plus proche déjà choisi, on tire un point avec une probabilité proportionnelle à `d2` (`r = rand() * sum(d2)` puis le premier indice dont `cumsum(d2)` atteint `r`). Les trois méthodes sont dans une seule cellule car Slate n'accepte qu'une cellule par nom défini.
"""

#%% code id=init_flags
function init_flags(::InitAlea, X, k)  # on pose les centroides de manières aleatoires
    n = size(X,2)
    flags = [rand(1:n)]
    while length(flags) < k
        i = rand(1:n)
        if !(i in flags)
            push!(flags, i)
        end
    end
    return X[:,flags]
end


function init_flags(::InitChoice , X , k) # on pose le premier centroides de manières aleatoires puis on place les suivants en ajoutant un poids en fct de la distance pour poser les drapeaux suivants
    n=size(X,2)
    flags=[rand(1:n)]
    while length(flags)<k
        d2=[minimum(distance(X[:,i],X[:,j]) for j in flags) for i in 1:n]
        r=rand()*sum(d2)
        c=cumsum(d2)
        for i in 1:n
            if c[i] >= r 
                push!(flags,i)
                break
            end
        end
    end
    return X[:,flags]
end;

#%% md id=assigned_txt
@md"""
**`assigned`.** Table `d2` des distances (une ligne par observation, une colonne par centroïde), `argmin` de chaque ligne (le centroïde le plus proche), puis inertie totale.
"""

#%% code id=assigned
function assigned(X,C)
    n,k = size(X,2) , size(C,2)
    d2 = zeros(n, k)
    for i in 1:n
        for j in 1:k
            d2[i, j] = distance(X[:, i], C[:, j])
        end
    end
    closer=[argmin(d2[i,:] ) for i in 1:n]  #argmin donne la position de la plus petite valeur
    total_distance=sum(d2[i,closer[i]] for i in 1:n)
    return closer , total_distance
end;

#%% md id=repo_txt
@md"""
**`mouv`.** Chaque centroïde devient la moyenne de son groupe, **variable par variable** (`mean(..., dims=2)` puis `vec`). Un groupe vide est replacé sur une observation tirée au hasard, car sa moyenne n'existe pas.
"""

#%% code id=repo
function mouv(X, closer, k)
    C = zeros(size(X, 1), k)
    for j in 1:k
        team = findall(closer .== j) #findall cherche où se trouvent les cases « vrai » dans une liste, et rend leurs numéros (position) sous une liste. et closer .== et pas == car .== parcourt pour chaque valeur de la liste et == demande si la liste entière est égale
        if length(team) == 0 # si personne associé au centroides on le positionne au hasard
            C[:, j] = X[:, rand(1:size(X, 2))]
        else
            C[:, j] =mean(X[:, team],dims=2)
        end
    end
    return C
end;

#%% md id=model_txt
@md"""
**`KMeansModel`.** Structure mutable : hyperparamètres (`k`, `max_iter`, `stop`, `init`) et résultats (`flags`, `closer`, `total_distance`, `n_iter`) que `fit!` remplit. Le constructeur à mots-clés (`;`) donne des valeurs par défaut.
"""

#%% code id=model
mutable struct KMeansModel <: AbstractModel
    k::Int 
    max_iter::Int 
    stop::Float64    # si distance des flags inférieur à stop on arrete
    init::AbstractModel 
    flags::Matrix{Float64} #ou sont les flags à la fin
    closer::Vector{Int} #le numero du groupe pour chaque personne 
    total_distance::Float64 #le score final (plus il est petit mieux c'est)
    n_iter::Int #combien de tours on a fait
end


KMeansModel(; k=3, max_iter=300, stop=1e-4, init=InitAlea()) =
    KMeansModel(k, max_iter, stop, init, zeros(0, 0), Int[], 0.0, 0)
;

#%% md id=fit_txt
@md"""
**`fit!` et `predict`.** `fit!` alterne `assigned` et `mouv` jusqu'à ce que les centroïdes bougent de moins que `stop` (ou `max_iter` tours), puis refait une dernière affectation pour que `closer` et `total_distance` correspondent aux centroïdes finaux. La graine rend les résultats reproductibles. `predict` réutilise `assigned`.
"""

#%% code id=fit
function fit!(m::KMeansModel,X)
    C=init_flags(m.init,X,m.k)
    n_iter=0

    for i in 1::m.max_iter
        n_iter=i      
        closer,_=assigned(X,C)      #,_ permet de "jeter a la poubelle" total_distance on aurait pu mettre aussi closer = assigned(X, C)[1]
        C_new=mouv(X,closer,m.k)
        dist_C=sum(distance(C[:,j],C_new[:,j]) for j in 1:m.k) # somme des distance entre la position du nouveau et de l'ancien centroide 
        C=C_new
        if dist_C < m.stop
            break
        end
    end
    closer , total_distance=assigned(X,C)
    m.flags=c
    m.closer=closer
    m.total_distance=total_distance
    m.n_iter=n_iter
    return m       
end;

#%% code id=predict
function predict(m::KMeansModel,X)
    closer , total_distance = assigned(X,m.flags)
    return closer
end;

#%% md id=journal
@md"""
## 6. Évolution du développement : erreurs rencontrées et leçons

Voici les principaux obstacles du développement de K-Means.

| Problème | Message ou symptôme | Cause | Correction | Ce que nous avons appris |
|---|---|---|---|---|
| Test d'initialisation | `UndefVarError: InitAleatoire not defined` | le type s'appelait `InitAlea` | utiliser le même nom partout | Julia distingue les noms exacts |
| Initialisation aléatoire | la fonction « tourne dans le vide » | `n = length(size(X,2))` valait 1, donc on ne pouvait jamais tirer deux indices différents | `n = size(X, 2)` | `size(X, 2)` est déjà un nombre |
| k-means++ | `no method matching +(::Generator, ::Generator)` | `minimum(...)` mal parenthésé : `d2` contenait des générateurs et non des nombres | `minimum(distance(...) for j in flags)` | différence entre générateur et valeur |
| Affectation | résultat `7839.0` au lieu de `19.0` | `X` du REPL contenait encore un ancien jeu de données | redéfinir `X` avant chaque test | l'état global du REPL peut fausser un test |
| Mise à jour des centroïdes | `indexed assignment with a single value to possibly many locations` | `mean` sans `dims=2` renvoyait un seul nombre | `vec(mean(X[:, team], dims=2))` | moyenne variable par variable |
| Utilisation dans le package | `UndefVarError: mean not defined in ScratchML` | `using Statistics` manquait dans le module | l'ajouter dans `src/ScratchML.jl` et dans `[deps]` | chaque module a son propre espace de noms |
| Remplissage de `d2` | `push!` sur une matrice | `push!` ajoute à une liste, pas à une matrice | `d2[i, j] = ...` après `zeros(n, k)` | listes contre matrices |

"""

#%% md id=cmp_intro
@md"""
## 7. Comparaison avec MLJ.jl : `fit!` et `predict`

On compare notre `KMeansModel` au `KMeans` de MLJ (`Clustering.jl` via `MLJClusteringInterface`) sur les **mêmes données** et avec le **même `k`**, uniquement sur les deux fonctions communes :

| | ScratchML | MLJ |
|---|---|---|
| Entraînement | `fit!(model, X)` | `fit!(machine)` avec `machine(model, X)` |
| Prédiction | `predict(model, X)` | `predict(machine, Xnew)` |
| Format des données | matrice `d × n` (une colonne par observation) | tableau `n × d` (une ligne par observation) |

Les numéros de groupes n'ont pas de sens en soi (le groupe 1 de l'un peut être le groupe 3 de l'autre) : on compare donc les partitions avec l'indice de Rand ajusté (ARI), qui vaut 1 si elles sont identiques.
"""

#%% code id=cmp_import
import ScratchML

#%% code id=cmp_data
import MLJ, MLJClusteringInterface
using Random
KMeansMLJ = MLJClusteringInterface.KMeans   # le K-Means de MLJ

# trois nuages gaussiens en 2D : 300 points pour l'entraînement, 60 nouveaux pour la prédiction
function nuages(n)
    centres = [0.0 4.0 2.0;
               0.0 0.5 4.5]                 # une colonne par centre
    return hcat([centres[:, j] .+ 1.1 .* randn(2, n) for j in 1:3]...)
end

X_cmp, X_new = (Random.seed!(42); (nuages(100), nuages(20)));
Xtab     = MLJ.table(permutedims(X_cmp));   # MLJ veut les observations en lignes
Xtab_new = MLJ.table(permutedims(X_new));

#%% code id=cmp_outils
function inertie(X, labels)    # même formule pour les deux implémentations
    total = 0.0
    for j in unique(labels)
        pts = X[:, labels .== j]
        c = vec(mean(pts, dims = 2))
        total += sum(distance(pts[:, i], c) for i in 1:size(pts, 2))
    end
    return total
end

function rand_ajuste(a, b)     # ARI : 1 = partitions identiques, 0 = hasard
    N = zeros(Int, maximum(a), maximum(b))
    for (i, j) in zip(a, b)
        N[i, j] += 1
    end
    c2(x) = x * (x - 1) / 2
    n_ij = sum(c2, N)
    n_a  = sum(c2, sum(N, dims = 2))
    n_b  = sum(c2, sum(N, dims = 1))
    attendu = n_a * n_b / c2(length(a))
    return (n_ij - attendu) / ((n_a + n_b) / 2 - attendu)
end;

#%% md id=cmp_fit_txt
@md"""
**`fit!`.** Même graine avant chaque entraînement, et initialisation k-means++ chez nous (c'est celle de MLJ par défaut). On appelle `MLJ.fit!` avec son préfixe pour ne pas le confondre avec notre `fit!`.
"""

#%% code id=cmp_fit
Random.seed!(1)
m_nous = ScratchML.fit!(ScratchML.KMeansModel(; k = 3, init = ScratchML.InitChoice()), X_cmp);

Random.seed!(1)
mach_mlj = MLJ.machine(KMeansMLJ(k = 3), Xtab)
MLJ.fit!(mach_mlj, verbosity = 0);
lab_mlj = MLJ.report(mach_mlj).assignments;

#%% md id=cmp_predict_txt
@md"""
**`predict`.** On prédit les groupes de 60 points que ni l'un ni l'autre n'a vus à l'entraînement. `MLJ.int` convertit la sortie de MLJ (des étiquettes catégorielles) en entiers.
"""

#%% code id=cmp_predict
pred_nous = ScratchML.predict(m_nous, X_new);

pred_mlj  = MLJ.int(MLJ.predict(mach_mlj, Xtab_new));

#%% code id=cmp_resultats
resultats = (
    inertie_ScratchML = m_nous.total_distance,
    inertie_MLJ       = inertie(X_cmp, lab_mlj),
    ARI_fit           = rand_ajuste(m_nous.closer, lab_mlj),     # partitions d'entraînement
    ARI_predict       = rand_ajuste(pred_nous, pred_mlj),        # prédictions sur de nouveaux points
)

#%% md id=cmp_lecture
@md"""
**Lecture.** Sur ce jeu de données, notre `fit!` et notre `predict` donnent exactement les mêmes résultats que ceux de MLJ : la même inertie (706,56), et un indice de Rand ajusté de 1 aussi bien sur les données d'entraînement que sur 60 nouveaux points. Les deux implémentations aboutissent donc à la même partition. Ce résultat est obtenu avec une graine fixée et des groupes bien séparés ; avec d'autres graines ou des groupes plus proches, l'initialisation pourrait mener à un autre minimum local, sans que ce soit une erreur de code.
"""

#%% md id=logreg
@md raw"""
## 8. La regression logistique

On veut expliquer une variable binaire Y=0 ou 1 par $n$ variables explicatives $(X_1,\dots,X_n)$.   
   
Pour ça on note 
$$p=P(Y=1|X)$$
et on introduit le LOGIT de p
$$ LOGIT (p)=ln(\frac{p}{1-p}). $$

Pour une réalistation $x=(x_1,\dots,x_n)$  
On approche le LOGIT par 
$$  ln(\frac{p}{1-p})=a_0+a_1x_1+\dots+a_nx_n$$
et en inversant on obtient une formule pour p,
$$ \sigma(x)=p=\frac{1}{1+e^{-(a_0+a_1x_1+\dots+a_nx_n)}}. $$
On veut estimer le vecteur $a=(a_0,\dots,a_n)$ par le maximum de vraisemblance.

# Visualisation
On a la fonction sigmoïde en bleu et notre seuil en rouge.   
Les points représente une prédiction de la classe d'une ligne :  
Au dessus du seuil -> classe 1   
En dessous -> classe 0   
Les points coïncide lorsque les coefficent a_0, a_a, a_F, a_H sont au valeurs de a_réel  
$$a_{réel}=[-1,-0.3,-0.2,0.9]. $$
# Plan du programme
On s'inspire du [code python d'une régression logistique](https://www.kaggle.com/code/fareselmenshawii/logistic-regression-from-scratch#Model).   
Fonction :   
1)LogReg(a) regression logistique avec vecteur a fixée   
2)Fit(DataFrame ou un duo var explicative et var a expliquer,LogReg)->fonction LogReg avec vecteur a optimisé par max vraisemblance    
3)Predict(DataFrame ou vecteur,LogReg) a chaque ligne d'un dataframe donne le résultat de la regression logistique entrainée.  


# LogReg
mutable struct LogReg contenant un vecteur réel

# Fit(Data,LogReg)
Le Data contient les variables explicative X et la variable a expliquer Y.  
Calcul du maximum de vraisemblance (descente de gradient)
"""

#%% code id=c1fad9
using DataFrames
using MLJ
using ScratchML

#On utilise MLJ pour faire un dataset artificiel pour la régression logistique
n=200
p=2

centre=[-10 -10; 10 10]

X_mat, y = make_blobs(n, p; centers=centre, as_table=false)


model=LogReg()

ScratchML.fit!(model,X_mat,y .- 1)

y_pred=ScratchML.predict(model,X_mat)

#Précision
println("\nPrécision =",accuracy( y .-1 , y_pred)*100,"%")

println("\nOn a un grande précision quand les centres sont éloignés")

index=Bool.(y .- 1)

echart(series(:scatter,X_mat[index,1],X_mat[index,2]),series(:scatter,X_mat[.!index,1],X_mat[.!index,2]))

#%% code id=dceefb
using DataFrames
using MLJ
using ScratchML

#On utilise MLJ pour faire un dataset artificiel pour la régression logistique
n=2000
p=2

centre=[-1 0; 0 1]

X_mat, y = make_blobs(n, p; centers=centre, as_table=false)


model=LogReg()

ScratchML.fit!(model,X_mat,y .- 1)

y_pred=ScratchML.predict(model,X_mat)

#Précision
println("\nPrécision =",accuracy( y .-1 , y_pred)*100,"%")

println("\nOn a une précision plus faible les ensembles se superposent")

index=Bool.(y .- 1)

echart(series(:scatter,X_mat[index,1],X_mat[index,2]),series(:scatter,X_mat[.!index,1],X_mat[.!index,2]))

#%% code id=2ed351

#%% md id=7
@md"""
## 9. Tester le package et vérifier son installation

Un package n'est utile que si quelqu'un d'autre peut l'installer et s'en servir sans rien modifier. Nous avons donc deux fichiers de test, qui ne répondent pas à la même question.

| | `test/runtests.jl` | `Exemples/test_installation.jl` |
|---|---|---|
| **Question posée** | Le code est-il correct ? | L'enseignant pourra-t-il l'installer et l'utiliser ? |
| **Nature** | tests unitaires (`@testset`, `@test`) | script qui joue le rôle de l'enseignant |
| **Fait partie du package ?** | oui, c'est la convention de Julia | non, c'est un exemple à part |
| **Lancé par** | `Pkg.test("ScratchML")` | `julia --startup-file=no Exemples/test_installation.jl` |
| **Environnement** | temporaire, créé par `Pkg.test` à partir du `Project.toml` | temporaire et **vide**, créé par le script |
| **Ce qui est vérifié** | les noms exportés et le K-Means (inertie, deux initialisations, prédiction) : 23 tests | l'installation (depuis GitHub ou depuis le dossier local), `using ScratchML`, les exports, des scénarios K-Means, puis `Pkg.test` |
| **Résultat** | tableau `Test Summary` (réussis sur total) | lignes `[OK]` ou `[ECHEC]`, résumé, code de sortie 0 ou 1 |

**Pourquoi les deux ?** `runtests.jl` détecte une erreur dans le code. `test_installation.jl` détecte ce que `runtests.jl` ne voit pas : une dépendance oubliée dans `[deps]`, un fichier jamais envoyé sur GitHub, un chemin qui n'existe que sur notre ordinateur. Comme il part d'un environnement vide, il reproduit ce que verra l'enseignant.

**Résultat final.** Version GitHub : 18 vérifications sur 18, et 23 tests sur 23 dans `Pkg.test`.
"""

#%% md id=outils
@md"""
## 10. Outils testés pendant le projet

Au-delà du code, nous avons testé des outils vus en cours.

| Outil | Ce que nous avons testé | Verdict |
|---|---|---|
| KaimonSlate | notebook réactif, cellules| Le lancement demande un peu de configuration (commande `slate`, chemin), mais ensuite texte, code et résultats sont réunis, les valeurs affichées dans le texte se mettent à jour toutes seules. |
| ECharts (`echart`) | graphiques interactifs | Très court à écrire et interactif|
| CairoMakie | figures statiques (nuages de points, boxplot) | Plus de rédaction |
| Multiple dispatch | ajout d'une stratégie sans modifier `fit!`  | L'outil du cours le plus utile pour nous : une fonction, plusieurs méthodes selon le type. |
"""

#%% md id=bilan
@md"""
## 11. Bilan 
Ce premier projet projet rélaisé en julia nous a permis de nous initier à la programmation en julia et aux spécificités que propose ce langage de programmation.Ce projet nous a également appris la manière dont les differents dossiers et fichiers doivent être organisés dans un projet julia.

le dossier source(src) contient uniquement les fichiers relatives aux dévéloppements des differentes fonctionalités de notre projet et ce dossier contient surtout un fichier important qui servira à exporter les differentes fonctions et actions qui ont été développées.

Chaque projet julia dispose de son propre environnement c'est à dire listes des differents package nécessaire à l'exécution de toutes les fonctionnalités développées.Ces package sont dans un fichier particulier(Project.toml) ce qui permet à tout autre utilisateur julia ne disposant du même environnement de recréer un clone de cet environnement afin d'exécuter en local les differentes fonctionalités développées.

Sur le plan applicatif ; ce projet nous a aussi initié au traitement des données sur julia et au machine learning notamment avec la bibliothèque MLJ qui continent les algorithmes prédefinis de classifaction de régression logisitique,K-Means et DecisionTree.Le jeu de données utilisé pour faire les tests provient de Kaggle.com et présente à la base des valeurs manquantes et des colonnes non numériques.Une fois les traitements sur les données réalisées , on a obtenu un jeu de données sans valeurs manquante et prêt à l'emploi.

Pour mener à bien ce projet , on a utilisé des outils de travail collaboratifs et de contrôle de gestion comme git et github qui nous ont permis de gérer tout au long du semestre les differentes version de notre projet de à chaque fois garder la meilleure version.



"""

# ╔═╡ Slate.env · notebook packages (auto-maintained — manage via the package panel)
#   CairoMakie  13f3f980-e62b-5c42-98c6-ff1f3baf88f0
#   Clustering  aaaa29a8-35af-508c-8bc3-b662a17a0fe5
#   MLJ  add582a8-e3ab-11e8-2d5e-e98b27df1bc7
#   MLJClusteringInterface  d354fa79-ed1c-40d4-88ef-b8c7bd1568af
# ╚═╡
# ╔═╡ Slate.config · per-notebook settings (Settings panel)
#   docid = 55106b27-b155-45d0-995d-2b574e0477fd
#   format = 2
# ╚═╡
