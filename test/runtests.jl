using Test
using ScratchML

@testset "ScratchML" begin

    @testset "Exports" begin
        for nom in [:fit!, :predict, :KMeansModel, :InitAlea, :InitChoice,
                    :LogReg, :Arbre, :construire_arbre, :gini, :predire]
            @test nom in names(ScratchML)
        end
    end

    @testset "K-Means" begin
        X  = [1.0 2.0 3.0 10.0 11.0 12.0]
        X2 = [0.0 0.0 10.0 10.0;
              0.0 1.0 10.0 11.0]

        @test KMeansModel(k = 2).k == 2

        m = KMeansModel(k = 2)
        fit!(m, X)
        @test isapprox(m.total_distance, 4.0)

        for init in (InitAlea(), InitChoice())
            g = fit!(KMeansModel(k = 2, init = init), X).closer
            @test g[1] == g[2] == g[3]
            @test g[4] == g[5] == g[6]
            @test g[1] != g[4]
        end

        g2 = fit!(KMeansModel(k = 2), X2).closer
        @test g2[1] == g2[2]
        @test g2[3] == g2[4]
        @test g2[1] != g2[3]

        mm = fit!(KMeansModel(k = 2), X)
        p = predict(mm, [0.5 20.0])
        @test p[1] == mm.closer[1]
        @test p[2] == mm.closer[6]
    end

end