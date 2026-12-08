#!/usr/bin/env python3
"""Apply the link fixes to the 'edited' scratch mirror.

Each entry is (path, old, new). A replacement must occur exactly once,
otherwise the script aborts loudly (no silent drift).
"""
import sys

BASE = '/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/fix7links_agent/scratch/edited/'

EDITS = [
    # 1. internals/architecture.md deleted in d4b3918a -> architecture/architecture.md
    ('docs/src/api/flow_computation.md',
     '- [Architecture Overview](../internals/architecture.md) - Implementation details',
     '- [Architecture Overview](../internals/architecture/architecture.md) - Implementation details'),
    ('docs/src/manual/backward_policy.md',
     '- [Architecture Analysis](../internals/architecture.md) - Implementation details',
     '- [Architecture Analysis](../internals/architecture/architecture.md) - Implementation details'),
    ('docs/src/manual/migration.md',
     '- [Architecture Analysis](../internals/architecture.md) - Why changes were made',
     '- [Architecture Analysis](../internals/architecture/architecture.md) - Why changes were made'),
    ('docs/src/manual/overview.md',
     '- [Architecture Analysis](../internals/architecture.md) - Implementation decisions',
     '- [Architecture Analysis](../internals/architecture/architecture.md) - Implementation decisions'),
    # 2. mathematical_background / training_objectives live in guide/, not theory/
    ('docs/src/manual/backward_policy.md',
     '- [Mathematical Background](../theory/mathematical_background.md) - Theoretical foundations',
     '- [Mathematical Background](../guide/mathematical_background.md) - Theoretical foundations'),
    ('docs/src/manual/overview.md',
     '- [Mathematical Theory](../theory/mathematical_background.md)',
     '- [Mathematical Theory](../guide/mathematical_background.md)'),
    ('docs/src/manual/overview.md',
     '- [Theoretical Foundations](../theory/mathematical_background.md) - Mathematical details',
     '- [Theoretical Foundations](../guide/mathematical_background.md) - Mathematical details'),
    ('docs/src/manual/objectives.md',
     '- [Mathematical Background](../theory/training_objectives.md) - Theoretical details',
     '- [Mathematical Background](../guide/training_objectives.md) - Theoretical details'),
    ('docs/src/theory/flow_consistency.md',
     '- [Mathematical Background](mathematical_background.md) - Core GFlowNet theory',
     '- [Mathematical Background](../guide/mathematical_background.md) - Core GFlowNet theory'),
    # 3. internals/README.md
    #    known_limitations.md moved by R100 rename d4b3918a
    ('docs/src/internals/README.md',
     '3. Check [known_limitations.md](known_limitations.md) for areas needing work',
     '3. Check [known_limitations.md](development_guides/known_limitations.md) for areas needing work'),
    #    the two plan docs were deleted (aa074fec / 0709b6d1+aa074fec):
    #    minimal honest edit: unlink, keep text. FLAGGED for decision.
    ('docs/src/internals/README.md',
     '- **[training_reorganization_plan.md](development_guides/training_reorganization_plan.md)** - Training system refactoring guide',
     '- **training_reorganization_plan.md** - Training system refactoring guide (file removed from repo as outdated)'),
    ('docs/src/internals/README.md',
     '- **[visualization_fixes_plan.md](development_guides/visualization_fixes_plan.md)** - Visualization improvement plan',
     '- **visualization_fixes_plan.md** - Visualization improvement plan (file removed from repo as outdated)'),
    # 4. architecture/architecture.md wrong depth
    ('docs/src/internals/architecture/architecture.md',
     '- See [Partition Function Analysis](../theory/partition_function.md)',
     '- See [Partition Function Analysis](../../theory/partition_function.md)'),
    ('docs/src/internals/architecture/architecture.md',
     '- **API Documentation**: [Flow Computation API](../api/flow_computation.md)',
     '- **API Documentation**: [Flow Computation API](../../api/flow_computation.md)'),
    # 5. design_decisions.md
    ('docs/src/internals/architecture/design_decisions.md',
     'See [Why Flow Functions Are Required for Multi-Start Models](flow_functions_multistart.md) for detailed explanation.',
     'See [Why Flow Functions Are Required for Multi-Start Models](../implementation_notes/flow_functions_multistart.md) for detailed explanation.'),
    ('docs/src/internals/architecture/design_decisions.md',
     "- [Known Limitations](known_limitations.md) - What's missing",
     "- [Known Limitations](../development_guides/known_limitations.md) - What's missing"),
    ('docs/src/internals/architecture/design_decisions.md',
     '- [Contributing](../contributing.md) - How to help',
     '- [Contributing](../../../../CONTRIBUTING.md) - How to help'),
    # 6. developer_guide.md: internals/testing.md never existed;
    #    testing content lives in comprehensive_gflownet_rules.md ("Generic Testing Framework")
    ('docs/src/manual/developer_guide.md',
     '- [Testing Guide](../internals/testing.md) - Writing tests',
     '- [Testing Guide](../internals/development_guides/comprehensive_gflownet_rules.md) - Writing tests'),
    # 7. reference docs: repo-root src/ is three levels up, not two
    ('docs/src/reference/core_concepts.md',
     '- [src/core/balance.jl](../../src/core/balance.jl) - Loss functions',
     '- [src/core/balance.jl](../../../src/core/balance.jl) - Loss functions'),
    ('docs/src/reference/core_concepts.md',
     '- [src/training/objectives.jl](../../src/training/objectives.jl) - Objective enumeration',
     '- [src/training/objectives.jl](../../../src/training/objectives.jl) - Objective enumeration'),
    ('docs/src/reference/core_concepts.md',
     '- [src/training/losses.jl](../../src/training/losses.jl) - Loss computation',
     '- [src/training/losses.jl](../../../src/training/losses.jl) - Loss computation'),
    ('docs/src/reference/project_structure.md',
     '- [src/core/interface.jl](../../src/core/interface.jl) - Model creation API',
     '- [src/core/interface.jl](../../../src/core/interface.jl) - Model creation API'),
    ('docs/src/reference/project_structure.md',
     '- [src/training/training.jl](../../src/training/training.jl) - Training API',
     '- [src/training/training.jl](../../../src/training/training.jl) - Training API'),
    ('docs/src/reference/project_structure.md',
     '- [src/training/objectives.jl](../../src/training/objectives.jl) - Training objectives',
     '- [src/training/objectives.jl](../../../src/training/objectives.jl) - Training objectives'),
    ('docs/src/reference/project_structure.md',
     '- [src/core/types.jl](../../src/core/types.jl) - Type definitions',
     '- [src/core/types.jl](../../../src/core/types.jl) - Type definitions'),
    ('docs/src/reference/project_structure.md',
     '- [src/core/interface.jl](../../src/core/interface.jl) - High-level API',
     '- [src/core/interface.jl](../../../src/core/interface.jl) - High-level API'),
    ('docs/src/reference/project_structure.md',
     '- [src/training/losses.jl](../../src/training/losses.jl) - Loss functions',
     '- [src/training/losses.jl](../../../src/training/losses.jl) - Loss functions'),
    # 8. png moved R100 in 14a406c5 into archive/
    ('examples/core_features/visualization/DEMO_RESULTS.md',
     '![Training Curves](../../../test/visualization/results/real_training_demo/training_curves.png)',
     '![Training Curves](../../../test/visualization/archive/results/real_training_demo/training_curves.png)'),
    # 9. GFLOWNET_DOCUMENTATION.md deleted in 452123c1; docs landing page is docs/src/index.md
    #    visible text updated to name the new path (FLAGGED)
    ('examples/feature_acquisition/DOCUMENTATION.md',
     'see [`docs/GFLOWNET_DOCUMENTATION.md`](../../docs/GFLOWNET_DOCUMENTATION.md).',
     'see [`docs/src/index.md`](../../docs/src/index.md).'),
    ('examples/feature_acquisition/DOCUMENTATION.md',
     '- [`docs/GFLOWNET_DOCUMENTATION.md`](../../docs/GFLOWNET_DOCUMENTATION.md) - Comprehensive framework documentation',
     '- [`docs/src/index.md`](../../docs/src/index.md) - Comprehensive framework documentation'),
    ('examples/feature_acquisition/README.md',
     '- **[`docs/GFLOWNET_DOCUMENTATION.md`](../../docs/GFLOWNET_DOCUMENTATION.md)** - Main framework documentation',
     '- **[`docs/src/index.md`](../../docs/src/index.md)** - Main framework documentation'),
    # 10. .cursor/rules/ removed (ce36156e); rule content migrated to .claude/critical_context/ in 93a1cac5
    #     visible text updated (FLAGGED)
    ('examples/feature_acquisition/DOCUMENTATION.md',
     '- [Cursor Rules](../../.cursor/rules/) - Development standards and patterns',
     '- [Claude Critical Context](../../.claude/critical_context/) - Development standards and patterns'),
    ('examples/feature_acquisition/README.md',
     'For development guidelines, see the [Cursor rules](../../.cursor/rules/) and main project documentation.',
     'For development guidelines, see the [Claude critical context](../../.claude/critical_context/) and main project documentation.'),
]


def main():
    from collections import defaultdict
    per_file = defaultdict(list)
    for path, old, new in EDITS:
        per_file[path].append((old, new))
    failures = []
    for path, pairs in per_file.items():
        with open(BASE + path, encoding='utf-8') as f:
            text = f.read()
        for old, new in pairs:
            n = text.count(old)
            if n != 1:
                failures.append((path, n, old[:70]))
                continue
            text = text.replace(old, new)
        with open(BASE + path, 'w', encoding='utf-8') as f:
            f.write(text)
    if failures:
        for p, n, frag in failures:
            print(f'FAIL {p}: {n} matches for {frag!r}')
        sys.exit(1)
    print(f'applied {len(EDITS)} edits across {len(per_file)} files')


if __name__ == '__main__':
    main()
