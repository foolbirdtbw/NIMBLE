# NIMBLE Reviewer Submission Package

Prepared on 2026-05-29 for blind review.

## Contents

- `01_Response_to_Reviewers/`
  - `Response_to_Reviewers.pdf`
  - `Response_to_Reviewers.tex`
- `02_Blinded_Manuscript/`
  - `NIMBLE_blinded.pdf`
  - `source/`: blind manuscript LaTeX source, bibliography files, CAS template files, and only the figures referenced by the blind manuscript.
- `03_Supplementary_Figures/`
  - `Supplementary_Figures.pdf`
  - `source/`: supplementary figure LaTeX source and referenced figure files.
- `04_Reproducibility_Artifact/`
  - `NIMBLE_reproducibility_artifact.zip`: anonymized reviewer artifact with core code, experiment scripts, environment files, compact raw/summary outputs, and table-generation files.

## Notes

- The package intentionally uses `NIMBLE_blinded.*` rather than the non-blind manuscript.
- Author names, affiliations, biographies, acknowledgements, and author photos are not included.
- The reproducibility artifact excludes raw provenance datasets, checkpoints, cached embeddings, and third-party baseline implementations.
- The older red/green comparison file is not included because it does not reflect the final post-experiment manuscript state.
