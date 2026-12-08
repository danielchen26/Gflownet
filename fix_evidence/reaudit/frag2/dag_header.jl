"""
The fragment-based molecular DAG is a LATTICE, not a tree, so P_B = 1 is not its
unique-parent value: the domain has to supply the parent SET, and this file pins what
that set must agree with.

WHAT THIS FILE USED TO ASSERT, AND WHY IT PASSED ANYWAY

The previous version walked eight fragments to depth 4, keyed states by `MolState`,
found 65 nodes with none reached by more than one path, and concluded that
`find_parent_for_action` returning `nothing` -- hence P_B = 1 per edge -- was the
exact unique-parent value rather than an approximation.

Two omissions made that green meaningless.

 1. `TerminateMolAction` was left out of the action list, so the walk never reached a
    terminal state. A terminal state is where the reward lives and where the
    multiplicity concentrates: `apply_action(::TerminateMolAction, s)` runs
    `finalize_smiles`, which DELETES every remaining dummy atom, so the three
    distinct states left by starters 41, 42 and 43 all collapse onto `c1ccccc1`.

 2. `MolState` equality compares the RAW stored SMILES, and that string is a function
    of build history rather than of the molecule. `join_fragment` parses each incoming
    fragment with `MolFromSmarts`, so the fragment added LAST leaves query bonds in
    the output: order [41, 1, 2] stores `C1:C:C:C(c2ccccc2-c2ccccc2):N:C:1` while
    order [41, 2, 1] stores `C1:C:C:C(c2ccccc2-c2ccccn2):C:C:1`. Both are
    `c1ccc(-c2ccccc2-c2ccccn2)cc1`. `finalize_smiles` erases the artifact, which is
    exactly why the collisions surface at the terminal states.

So the old 65 was never a node count. It is the number of distinct join sequences --
the number of trajectories -- and those 65 trajectories land on 41 distinct molecules.

WHAT IS TRUE

Exhaustive enumeration of the instance below, MEASURED 2026-08-31 and re-measured
2026-12-07 (scripts/rea_frag_pathcount.jl):

    50 non-terminal + 41 terminal = 91 canonical nodes
    in-degree histogram over all 91:      1 => 72, 2 => 15, 3 => 3, 4 => 1
      the 15 in-degree-2 nodes are non-terminal (joins that commute)
      the 4 higher ones are terminal (the finalize_smiles collapse):
      c1ccccc1, c1ccc(-c2ccccc2)cc1, c1ccc(-c2ccccn2)cc1, c1ccc(-c2ccsc2)cc1
    terminal n_paths histogram:           1 => 22, 2 => 15, 3 => 3, 4 => 1
      65 trajectories over 41 terminals
    Z_true = sum_x R(x)            = 28.4957
    Z_PB1  = sum_x n_paths(x) R(x) = 45.4131   (ratio 1.5937)
    TV(R/Z , n R / sum n R)        = 0.1965

WHAT THIS FILE ASSERTS NOW

 1. The parent set comes from `GFlowNet.enumerated_parents`, and the singular
    `find_parent_for_action` has no answer for a MolState -- it returns `nothing` and
    must not throw, because it is called from inside the loss and the training loop
    records a thrown loss as NaN. With recording switched off, `backward_parent_states`
    is empty and the P_B = 1 fallback is warned about at training entry. With the
    exact table served, or with recording on, the query answers and the warning is
    gone. The exact table is served only to a model whose action list is the one it
    was built for, and a recorded edge only to a model whose action list contains its
    action.

 2. The DAG really is a lattice, at the measured multiplicity, compared by the
    CANONICAL form the reward path uses. This is what P_B = 1 costs, and it is what
    the tables of assertion 3 are checked against.

 3. The exact table agrees with the enumeration node for node, and P_B normalises.

 4. The oracle checks itself. With P_B uniform over the enumerated parents, the
    backward measure sum_tau P_B(tau | x) must be exactly 1 at every terminal, and
    with P_B = 1 it must be exactly n_paths(x). Those are identities, not
    measurements, so they fail if the enumeration's parent sets are wrong.

The law the trained sampler follows with each of the three modes is measured in
test_fragment_law.jl.
"""
