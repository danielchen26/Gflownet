# Feature acquisition training examples

All versioned launchers use the repository project and record actual losses and sampled terminal selections. The [feature acquisition guide](../README.md) describes each reward and starting mask. The historical code and static reports can be read at [the previous version](https://github.com/danielchen26/Gflownet/tree/d1f64f4da191b9463f9de20a5ae2013a04d1db9f/examples/feature_acquisition/archive).

- `v1/run_v1.jl`, `v2/run_v2.jl` and `v3/run_v3.jl` each run one protocol and render its measurements.
- `run_both.jl` and `run_both_versions.jl` run V2 and V3 in separate Julia processes and propagate their exit status.
- The V2/V3 `*_direct.jl` launchers use the same versioned protocol. They retain existing files outside the named measurements.
- `development_files/feature_acquisition_modern.jl` trains the feature-value policy with its positive reward baseline.
- `development_files/visualization.jl DIRECTORY` and `report_generation.jl DIRECTORY` read CSVs written by the training protocol. Running either without a directory first measures a new V2 run.
- `development_files/cleanup.jl DIRECTORY` removes the known generated files in `DIRECTORY/v2_results` and `DIRECTORY/v3_results`. Other files are retained.

Use a fresh output directory to keep historical reports separate from new runs.
