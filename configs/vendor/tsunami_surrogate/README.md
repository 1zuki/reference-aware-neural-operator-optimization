# Vendored parent snapshots

These files are static snapshots from the adjacent `tsunami-surrogate` repo at
the source commit recorded in `vendor_provenance.json`. They are reference
material only; runtime code imports only the local Python package under
`src/vendor/`. Parent data, normalization artifacts, checkpoints, and outputs
are intentionally not included.

Preprocessing YAML files retain parent-relative data/config paths and require
the parent environment and artifacts. They are preserved to document the
scientific contract, not as standalone commands in this repository. The local
training configs should be authored separately and point to local converted
matched-reference `.npz` artifacts.
