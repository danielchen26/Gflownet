# Tests for Docking-Based Reward Integration (Gap 2)
# Validates: sigmoid normalization, objective integration, target config,
# proxy model API, and backward compatibility

using Test

include(joinpath(@__DIR__, "test_setup.jl"))

# RDKit availability comes from the single gate in test/fixtures/molecular.jl
# (loaded by test_setup.jl above), which also logs WHY it is unavailable. The
# name is file-local because test_diversity.jl defines its own; both used to
# write `const _rdkit_available` into Main.
const _rdkit_avail_docking = RDKIT_AVAILABLE

@testset "Docking Integration" begin

    # All eight testsets below are RDKit-only. @info is not enough: a skipped
    # suite must be as visible as a failing one, and must carry the reason.
    if !_rdkit_avail_docking
        @warn "ALL 8 docking testsets SKIPPED" reason = rdkit_reason()
    end

    @testset "sigmoid normalization" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            # Center point should map to 0.5
            @test RDKitBridge.sigmoid_normalize(-6.0) ≈ 0.5 atol=1e-6

            # More negative (better binder) → higher score
            @test RDKitBridge.sigmoid_normalize(-10.0) > 0.5
            @test RDKitBridge.sigmoid_normalize(-12.0) > RDKitBridge.sigmoid_normalize(-10.0)

            # Less negative (weaker binder) → lower score
            @test RDKitBridge.sigmoid_normalize(-2.0) < 0.5
            @test RDKitBridge.sigmoid_normalize(0.0) < RDKitBridge.sigmoid_normalize(-2.0)

            # All values should be in (0, 1)
            for score in [-15.0, -10.0, -6.0, -3.0, 0.0, 5.0]
                normalized = RDKitBridge.sigmoid_normalize(score)
                @test 0.0 < normalized < 1.0
            end

            # Monotonically decreasing (more negative = better)
            scores = [0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -12.0]
            normalized = [RDKitBridge.sigmoid_normalize(s) for s in scores]
            for i in 1:length(normalized)-1
                @test normalized[i] < normalized[i+1]
            end

            # Custom center and scale
            @test RDKitBridge.sigmoid_normalize(-8.0; center=-8.0, scale=1.0) ≈ 0.5 atol=1e-6
        end
    end

    @testset "docking target configuration" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            # Targets should be loaded from JSON
            targets = RDKitBridge.get_docking_targets()
            # May be empty if data/targets/targets.json doesn't exist in test env
            # but the API should not error
            @test targets isa Dict

            # has_docking_target depends on whether targets were loaded
            @test RDKitBridge.has_docking_target() isa Bool
            @test RDKitBridge.get_docking_target() isa String
        end
    end

    @testset "docking availability flags" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            @test RDKitBridge.is_docking_available() isa Bool
            @test RDKitBridge.is_proxy_available() isa Bool
        end
    end

    @testset "compute_all_objectives length" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            state = MolState("c1ccccc1", Int[], 1, true, zeros(Float32, 1024))
            objs = compute_all_objectives(state)
            # Was `if !isempty(objs)`, which would have hidden the whole check.
            @test !isempty(objs)
            if RDKitBridge.has_docking_target() && RDKitBridge.is_proxy_available()
                @test length(objs) == 5
            else
                @test length(objs) == 4
            end
            for (i, obj) in enumerate(objs)
                @test 0.0 <= obj <= 1.0
            end
        end
    end

    @testset "reward backward compatibility with docking" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            state = MolState("c1ccccc1", Int[], 1, true, zeros(Float32, 1024))
            r_single = GFlowNet.reward(state)
            @test r_single > 0.0
            @test isfinite(r_single)

            w4 = [0.25, 0.25, 0.25, 0.25]
            r_multi = GFlowNet.reward(state, w4)
            @test r_multi > 0.0
            @test isfinite(r_multi)

            objs = compute_all_objectives(state)
            # The 5-objective weight vector only applies when a docking target
            # AND a trained proxy are configured; without them the reward is a
            # 4-vector and a 5-weight call is genuinely wrong. Say which branch
            # ran instead of silently taking neither.
            if length(objs) == 5
                w5 = [0.2, 0.15, 0.1, 0.1, 0.45]
                r5 = GFlowNet.reward(state, w5)
                @test r5 > 0.0
                @test isfinite(r5)
            else
                @test length(objs) == 4
                @info "5-objective docking reward not exercised: no docking target / proxy" n_objectives = length(objs)
            end
        end
    end

    @testset "absent proxy reports unavailability" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            @test !RDKitBridge.is_proxy_available("untrained-fixture")
            @test_throws ArgumentError RDKitBridge.proxy_dock("CCO", "untrained-fixture")
            @test_throws ArgumentError RDKitBridge.proxy_dock_batch([zeros(Float32, 1024)], "untrained-fixture")

        end
    end

    @testset "DockingResult struct" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            result = RDKitBridge.DockingResult("c1ccccc1", -8.5, 3, 1500, "")
            @test result.smiles == "c1ccccc1"
            @test result.affinity_kcal == -8.5
            @test result.n_poses == 3
            @test result.runtime_ms == 1500
            @test isempty(result.error)

            # Error result
            err_result = RDKitBridge.DockingResult("bad", 0.0, 0, 0, "Invalid SMILES")
            @test !isempty(err_result.error)
        end
    end

    @testset "set_docking_target! validation" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            # Setting an unknown target should fail gracefully
            result = RDKitBridge.set_docking_target!("nonexistent_target_xyz")
            @test result == false

            # Original target should be preserved
            original = RDKitBridge.get_docking_target()
            RDKitBridge.set_docking_target!("nonexistent_target_xyz")
            @test RDKitBridge.get_docking_target() == original
        end
    end

    @testset "the proxy trains" begin
        if !_rdkit_avail_docking
            @test_skip "RDKitBridge not available"
        else
            # Synthetic, as scripts/validate_all_gaps.jl builds it: fingerprints of real
            # molecules and scores from their QED. `train_proxy!` used to throw on every call,
            # so `proxy_dock` had nothing but the neutral 0.5 to answer: the Python side applied
            # `float()` to scikit-learn's `best_loss_`, which is None after a fit with early
            # stopping (measured on scikit-learn 1.2.2), and scikit-learn itself raised from
            # `fit()` for ten samples or fewer.
            smiles = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)Cc1ccc(N)cc1",
                      "c1ccc2[nH]ccc2c1", "CSCC(C(=O)O)N", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
                      "OC(=O)c1ccccc1OC(C)=O", "CCOC(=O)c1ccccc1N", "CN1CCC[C@H]1c1cccnc1",
                      "CC(N)Cc1ccccc1", "O=C(N)c1ccncc1", "CC(C)(C)c1ccc(O)cc1",
                      "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "CC(=O)Nc1ccc(O)cc1", "OC(=O)CCc1ccccc1",
                      "c1ccc(cc1)C=O", "CC(C)NCC(O)COc1cccc1", "NCCCCC(N)C(=O)O", "CC(=O)O",
                      "CCCCO", "c1ccncc1", "Oc1ccccc1", "CCOCC", "C1CCCCC1", "Clc1ccccc1"]
            fps = [RDKitBridge.compute_fingerprint(s) for s in smiles]
            scores = [begin
                          p = RDKitBridge.compute_mol_properties(s)
                          p === nothing ? -3.0 : -3.0 - 6.0 * p.qed
                      end for s in smiles]
            # Below the early-stopping threshold of 20 samples and above it.
            for n in (3, 12, length(smiles))
                target = n == 3 ? "" : "synthetic-fixture"
                result = RDKitBridge.train_proxy!(fps[1:n], scores[1:n]; target_id=target)
                @test Set(keys(result)) == Set(["r2_score", "rmse", "n_samples"])
                @test result["n_samples"] == n
                @test isfinite(result["rmse"]) && result["rmse"] >= 0
                @test isfinite(result["r2_score"])
                @test RDKitBridge.is_proxy_available(target)
                @test RDKitBridge.proxy_target() == target
                @test !RDKitBridge.is_proxy_available("other")
                @test_throws ArgumentError RDKitBridge.proxy_dock("CCO", "other")
                single = RDKitBridge.proxy_dock("CCO", target)
                @test 0.0 <= single <= 1.0
                batch = RDKitBridge.proxy_dock_batch(fps[1:2], target)
                @test batch ≈ [single, RDKitBridge.proxy_dock(smiles[2], target)]
                @test_throws ArgumentError RDKitBridge.proxy_dock("invalid smiles", target)
                generation = RDKitBridge.proxy_generation()
                @test_throws ArgumentError RDKitBridge.train_proxy!(fps[1:2], [Inf, 0.0]; target_id="bad")
                @test RDKitBridge.proxy_generation() == generation
                @test RDKitBridge.proxy_dock("CCO", target) == single
            end
            # The rest of the suite reads the proxy as untrained; leave it as it was found.
            RDKitBridge._proxy_available[] = false
            @test_throws ArgumentError RDKitBridge.proxy_dock("CCO", "synthetic-fixture")
        end
    end
end
