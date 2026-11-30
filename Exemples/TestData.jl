using ScratchML
using DataFrames
using CSV
using Statistics
using StatsBase

"""Dans ce fichier ; on va essayer de transformer le fichier
titanic en un fichier prêt à utiliser pour notre entrainner nos modèles"""
df = CSV.read("data/Titanic-Dataset.csv",DataFrame)

first(df,5)# Le jeu de données possède 12 colonnes(variables)

"""La fonction suivante affiche le nom de chaque colonne dans le 
dataframe passé en argument,le type de chaque colonne,le nombre de valeurs
manquantes,et le pourcentage de valeurs manquantes"""

function exploration_donnes(df)
    noms = names(df)
    for nm in noms
        col = df[!,nm]
        nb_missing = count(ismissing,col)
        
        println(nm," : ",eltype(col)," --> ",nb_missing,"-->",nb_missing*100/length(col))
    end
end

exploration_donnes(df)

"""On a trois colonnes avec des valeurs manquantes 
Age : 19% de valeurs manquantes
Cabin : 77 % de valeurs manquantes
Embarked avec seulement 0.22% de valeurs manquantes"""

function supprime_val_manquante(df,seuil) # cette fonction supprime les colonnes avec plus de seuil  
                                    #  en pourcentage de valeurs manquantes
    noms = names(df)
    for nm in noms
        col = df[!,nm]
        nb_missing = count(ismissing,col)
        pourcentage = nb_missing*100/length(col)
        if pourcentage > seuil
            select!(df,Not(nm))
        end
        
    end
    return df
    
end


df_not_missing  = supprime_val_manquante(df,70)#ici on prend un seuil de 70%

"""On va remplacer les valeus manquantes dans Age(quantitative) par la moyenne des ages
et dans Embarked (qualitative) par le classe la plus représentée"""

transform!(df_not_missing, 
    :Age => (x -> coalesce.(x, mean(skipmissing(x)))) => :Age,
    :Embarked => (x -> coalesce.(x, mode(skipmissing(x)))) => :Embarked
)

exploration_donnes(df_not_missing) # df est maintenant sans valeurs manquantes 

select!(df_not_missing,Not([:PassengerId,:Name,:Ticket]))

"""Les trois colonnes supprimées ci-dessus sont des colonnes utilisé pour enrégistrer 
les clients donc ne sont pas pertinants pour notre entrainement """

exploration_donnes(df_not_missing)

#Encodage en numérique du SEX

unique(df_not_missing.Sex) #Les modalités de la variable SEX

df_not_missing.Sex = Int.(df_not_missing.Sex .== "female")

exploration_donnes(df_not_missing)

unique(df_not_missing.Embarked) #Modaités de la variables Embarked

#Encodage en numérique de Embarked qui a trois modalités 

for val in unique(df_not_missing.Embarked)
    df_not_missing[!, "Embarked_$val"] = Int.(df_not_missing.Embarked .== val)
end

select!(df_not_missing, Not(:Embarked))

exploration_donnes(df_not_missing)

CSV.write("data/Titanic_propre.csv", df_not_missing)

"""On a maitenant un fichier Titanic_proper.csv pour faire l'entrainnement et les tests""" 
