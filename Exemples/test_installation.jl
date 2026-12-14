# Exemples/test_installation.jl : simule l'installation du package par l'enseignant
#   julia --startup-file=no Exemples\test_installation.jl          (version GitHub)
#   julia --startup-file=no Exemples\test_installation.jl local    (dossier local)
#   ajouter "notest" pour sauter Pkg.test
using Random
using Pkg

const URL = "https://github.com/Skytaine/ScratchML.jl"
const MODE = "local" in ARGS ? "local" : "github"
const RUN_PKG_TEST = !("notest" in ARGS)

const resultats = Tuple{String,Bool}[]

function check(test::Function, nom::String)
    ok = try
        test() === true
    catch e
        println("      erreur : ", first(sprint(showerror, e), 300))
        false
    end
    push!(resultats, (nom, ok))
    println(ok ? "  [OK]     " : "  [ECHEC]  ", nom)
end

println("Julia ", VERSION, " | mode : ", MODE)
t0 = time()

println("\n== 1. Environnement vide et installation ==")
Pkg.activate(temp = true)
if MODE == "local"
    Pkg.develop(path = dirname(@__DIR__))
else
    Pkg.add(url = URL)
end

println("\n== 2. Chargement du package ==")
using ScratchML
println("  [OK]     using ScratchML")

println("\n== 3. Noms exportés ==")
for nom in [:fit!, :predict, :KMeansModel, :InitAlea, :InitChoice,
            :LogReg, :Arbre, :construire_arbre, :gini, :predire]
    check("exporté : $nom") do
        nom in names(ScratchML)
    end
end

println("\n== 4. K-Means ==")
X  = [1.0 2.0 3.0 10.0 11.0 12.0]
X2 = [0.0 0.0 10.0 10.0;
      0.0 1.0 10.0 11.0]
X3 = [1.0 1.1 0.9 5.0 5.1 4.9;
      1.0 0.9 1.1 5.0 4.9 5.1]

check("KMeansModel(k = 2) avec arguments nommés") do
    KMeansModel(k = 2).k == 2
end

check("fit! : inertie minimale = 4 sur le jeu de 6 points") do
    m = KMeansModel(k = 2)
    fit!(m, X)
    isapprox(m.total_distance, 4.0)
end

for init in (InitAlea(), InitChoice())
    check("fit! avec $(typeof(init)) : deux groupes corrects") do
        g = fit!(KMeansModel(k = 2, init = init), X).closer
        g[1] == g[2] == g[3] && g[4] == g[5] == g[6] && g[1] != g[4]
    end
end

check("fit! avec deux variables par observation") do
    g = fit!(KMeansModel(k = 2), X2).closer
    g[1] == g[2] && g[3] == g[4] && g[1] != g[3]
end

check("predict sur de nouvelles observations") do
    m = fit!(KMeansModel(k = 2), X)
    p = predict(m, [0.5 20.0])
    p[1] == m.closer[1] && p[2] == m.closer[6]
end

check("reproductibilité : même graine, mêmes centroïdes") do
    Random.seed!(7)
    a = fit!(KMeansModel(k = 2), X3).flags
    Random.seed!(7)
    b = fit!(KMeansModel(k = 2), X3).flags
    a == b
end

if RUN_PKG_TEST
    println("\n== 5. Tests du package (Pkg.test) ==")
    println("   (échec normal s'il n'existe pas de fichier test/runtests.jl)")
    check("Pkg.test(\"ScratchML\")") do
        Pkg.test("ScratchML")
        true
    end
end

println("\n== Résumé ==")
nb_ok = count(r -> r[2], resultats)
println(nb_ok, " test(s) réussi(s) sur ", length(resultats), " en ", round(time() - t0; digits = 1), " s")
for (nom, ok) in resultats
    ok || println("  [ECHEC]  ", nom)
end
exit(nb_ok == length(resultats) ? 0 : 1)