using ScratchML
using BenchmarkTools
using MLJ
using CSV
using DataFrames
using  StatisticalMeasures
using MLJDecisionTreeInterface

# Evaluation des optimisations en temps et en mémoire

df = CSV.read("data/Titanic_propre.csv",DataFrame)
println(df)

names(df)
y = df.Survived
X = Matrix{Float64}(select(df, Not(:Survived))) # Variables explicatives 
A = df.Age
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
    stratify=y,
    rng=42
)

@btime construire_arbre(Matrix{Float64}(X_train),y_train)
@btime construire_arbreO(Matrix{Float64}(X_train),y_train)

# Test avec l'arbre de Décision de MLJ
typeof(y_test)
print(y_test)


# Entrainement de mon modèle avec le jeu de données Titanic_propre
Arbre_test = construire_arbreO(Matrix{Float64}(X_train),y_train)


# predictions avec mon modèle entrainé
y_pred = predire(Arbre_test,Matrix{Float64}(X_test))

accuracy = Accuracy()(y_pred, y_test)
recall = TruePositiveRate()(y_pred, y_test)
f1 = FScore()(y_pred, y_test)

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

accuracy = Accuracy()(y_pred_julia, y_test)
recall = TruePositiveRate()(y_pred_julia, y_test)
f1 = FScore()(y_pred_julia, y_test)