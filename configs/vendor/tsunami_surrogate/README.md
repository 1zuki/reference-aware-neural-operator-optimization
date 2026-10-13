# Vendored parent snapshots

These files are static snapshots from the ignored `tsunami-surrogate` checkout at
the source commit recorded in `vendor_provenance.json`. They are reference
material only; runtime code imports the ignored parent checkout through the
`tsunami_surrogate` namespace. Parent data, normalization artifacts, checkpoints, and outputs
are intentionally not included.

Preprocessing YAML files retain parent-relative data/config paths and require
the parent environment and artifacts. They are preserved to document the
scientific contract, not as standalone commands in this repository. The local
training configs should be authored separately and point to local converted
matched-reference `.npz` artifacts.
