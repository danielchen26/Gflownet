# fix6_assemble_changelog.py -- build the final `## [Unreleased]` section of CHANGELOG.md
# from three sources, keeping each existing bullet verbatim:
#   1. the section as committed on main (covers the commits up to d0bae11d)
#   2. the verified draft for the 40 later commits, with the corrections recorded in
#      fix_evidence/fix6_verify/VERIFICATION_NOTES.md
#   3. the uncommitted fixes of this working tree, written from what was measured
#
#   python3 fix6_assemble_changelog.py <CHANGELOG.md> <DRAFT.md> <NEW_ENTRIES.md>
import pathlib, re, sys

changelog = pathlib.Path(sys.argv[1]).read_text()
draft = pathlib.Path(sys.argv[2]).read_text()
new = pathlib.Path(sys.argv[3]).read_text()

def sections(text):
    """Map '### Name' -> bullet text (verbatim) for one '## [Unreleased]' block."""
    out, name = {}, None
    for block in re.split(r"^### ", text, flags=re.M):
        m = re.match(r"([A-Za-z ]+)\n", block)
        if not m:
            continue
        out[m.group(1).strip()] = block[m.end():].strip("\n")
    return out

start = changelog.index("## [Unreleased]")
end = changelog.index("## [1.0.0]")
committed = sections(changelog[start:end])

fence = re.search(r"```markdown\n(.*?)\n```", draft, flags=re.S).group(1)

def correct(text, old, new):
    """Apply one correction from VERIFICATION_NOTES.md, or stop: a silent no-op here
    would put an entry the verification rejected into the changelog."""
    assert text.count(old) == 1, (text.count(old), old[:70])
    return text.replace(old, new)

draft = correct(draft,
    # correction 1: the helper is used by seventeen scripts in the final tree
    "thresholds re-derived from exact enumeration. Fifteen example scripts now use it.",
    "thresholds re-derived from exact enumeration. Seventeen example scripts use it.")
draft = correct(draft,
    # correction 2: DIRECT_FLOW_OBJECTIVE is first refused in d1f895bd
    "  (ee1ac911, a7b49e09, 3c5a29ac)",
    "  (ee1ac911, d1f895bd, a7b49e09, 3c5a29ac)")
draft = correct(draft,
    # the note about create_gflownet's default no longer holds in the final tree
    " `SIMPLE_ESTIMATION` remains available for rewards that genuinely sum to 1. Note the\n"
    "  low-level `create_gflownet` (`src/core/interface.jl`) still defaults to\n"
    "  `SIMPLE_ESTIMATION` — see Known issues. (ee1ac911)",
    " `SIMPLE_ESTIMATION` remains available for rewards that genuinely sum to 1. (ee1ac911)")
draft = correct(draft,
    # active learning enumerates parents in the final tree
    "- Molecular domains without parent enumeration (fragment generation, molecular design,\n"
    "  active learning) train with an explicit warning",
    "- Molecular domains without parent enumeration (fragment generation, molecular design)\n"
    "  train with an explicit warning")
draft = correct(draft,
    # corrections 3-5: three entries the draft missed
    "### Fixed\n\n- `compute_backward_probability`",
    "### Fixed\n\n"
    "- `log_Z` is stored with the element type of the network parameters. A `Float64`\n"
    "  `log_Z` inside a `Float32` `ComponentArray` promoted every layer to `Float64`;\n"
    "  the regression was latent until `LEARNABLE_ESTIMATION` became the default.\n"
    "  (ee1ac911)\n"
    "- `examples/core_features/direct_flow/direct_flow_demo.jl` trains\n"
    "  `DETAILED_BALANCE` models. It trained `DIRECT_FLOW_OBJECTIVE`, whose loss is\n"
    "  constant in the parameters, and had never run: it died on `df_losses[end]`\n"
    "  with a `BoundsError` on an empty vector. (8d69484e)\n"
    "- `compute_backward_probability`")
draft = correct(draft,
    "\n\n### Removed\n\n- `backward_probability`",
    "\n- `lattice_size` defaults to 1 in `create_molecular_design_model`\n"
    "  (`src/applications/molecular_design.jl`), was 3. `apply_action` ignores the\n"
    "  position of an added atom, so a 3x3x3 lattice gave 27 parallel edges to the\n"
    "  same child state and multiplied the applicability sweep by 27. Pass\n"
    "  `lattice_size = 3` for the old behaviour. (e57c1e7a)\n\n"
    "### Removed\n\n- `backward_probability`")

planned = sections(draft)
planned = sections(draft)
for needed in ["Seventeen example scripts use it.", "(ee1ac911, d1f895bd, a7b49e09, 3c5a29ac)",
               "molecular design)\n  train with an explicit warning", "the regression was latent until",
               "`DETAILED_BALANCE` models. It trained", "`lattice_size` defaults to 1"]:
    assert needed in draft, needed
assert "still defaults to\n  `SIMPLE_ESTIMATION` — see Known issues" not in draft
assert "active learning) train with an explicit warning" not in draft

mine = sections(new)

def combine(name, *parts):
    out = []
    for part in parts:
        text = part.get(name, "") if isinstance(part, dict) else part
        if text:
            out.append(text.strip("\n"))
    return "\n".join(out)       # one list per section; the sources are not separated

body = "\n\n".join(f"### {name}\n\n{combine(name, *sources)}" for name, sources in [
    ("Added", [committed, planned, mine]),
    ("Fixed", [committed, planned, mine]),
    ("Changed", [committed, planned.get("Changed", ""), planned.get("Internal", ""), mine]),
    ("Removed", [committed, planned, mine]),
    ("Known issues", [mine]),          # restated against the final tree; nothing is carried over
])
changelog = changelog[:start] + "## [Unreleased]\n\n" + body + "\n\n" + changelog[end:]
pathlib.Path(sys.argv[1]).write_text(changelog)

counts = {k: len(re.findall(r"^- ", v, flags=re.M)) for k, v in
          (("committed " + k, v) for k, v in committed.items())}
print("committed bullets:", counts)
print("final bullets:", {k: len(re.findall(r"^- ", v, flags=re.M)) for k, v in sections(body).items()})
