using ScratchML
using BenchmarkTools
using MLJ
using CSV
using DataFrames
using  StatisticalMeasures
using MLJDecisionTreeInterface

# Evaluation des optimisations en temps et en mémoire

df = CSV.read("data/Titanic_propre.csv",DataFrame)

y = df.Survived # Variable à expliquer
X = Matrix{Float64}(select(df, Not(:Survived))) # Variables explicatives 
A = df.Age # Une variable explicative pour tester certaines fonctions
@btime gini(y)
@btime entropie(y)
@btime best_split(A,y)
@btime best_splitO(A,y)
@btime meilleure_colonne(X,y)
@btime meilleure_colonneO(X,y)
@btime construire_arbre(X,y)
@btime construire_arbreO(X,y)


# Séparation des données de test et données d'entrainement

TARGET = df.Survived
Features = select(df, Not(:Survived))

(X_train, X_test), (y_train, y_test) = partition(
    (Features,TARGET),
    0.8,
    multi=true,
    shuffle=true,
    rng=42
)

#Performance en temps et en mémoire de mes algorithmes de construction des arbres
@btime construire_arbre(Matrix{Float64}(X_train),y_train)
@btime construire_arbreO(Matrix{Float64}(X_train),y_train)


# Entrainement de mon modèle avec le jeu de données Titanic_propre

Arbre_test = construire_arbreO(Matrix{Float64}(X_train),y_train)


# predictions avec mon modèle entrainé

y_pred = predire(Arbre_test,Matrix{Float64}(X_test))

""" Evaluation du modèle avec le jeu de donnée TITANIC_PROPRE """

#Dans cette fonction y1 est le vecteur des prédiction et y2 le vecteur de test

function evaluation_model(y1::AbstractVector,y2::AbstractVector)

    println("ACCURACY-->",Accuracy()(y1,y2))
    println("RECALL-->",TruePositiveRate(levels=[0,1])(y1,y2),)
    println("F1-SCORE-->",FScore(levels=[0,1])(y1,y2))

end


evaluation_model(y_pred,y_test)


""" Performances sur le même jeu de données avec l'arbre de Décision de 
julia """

DecisionTreeClassifier = @load DecisionTreeClassifier pkg=DecisionTree

modele = DecisionTreeClassifier()
y_train_julia = coerce(y_train, Multiclass)
y_test_julia = coerce(y_test, Multiclass)
modele_train =machine(modele,X_train,y_train)
mach = machine(modele,X_train,y_train_julia)
fit!(mach)
y_pred_julia = predict_mode(mach, X_test)

evaluation_model(y_pred_julia,y_test)
