# Provenance and disclosure scope

## Original research

The methodology behind this repository was developed during PhD research at Université Paris-Saclay / CentraleSupélec. The original research implementation and experiments were primarily developed in MATLAB.

## Public repository

The maintained code in this repository is an **independent Python/PyTorch reimplementation** based on the methodology, equations, pseudo-code and academic benchmark systems described in the public thesis and research publications.

The original MATLAB research code is intentionally **not distributed** here. The repository also excludes proprietary industrial system models, non-public datasets, Simulink assets, internal identifiers, and other employer-specific research artifacts.

Historical numerical values in `docs/HISTORICAL_RESULTS.md` are reported from the public thesis/publications for context. They are not regenerated from or bundled with the original MATLAB source.

## Third-party historical code

Historical research folders that incorporated third-party genetic-programming code, literature baselines, exploratory utilities, or other code with unclear redistribution status are not included.

## Scope of this review

This is a technical disclosure boundary for the repository, not legal advice or a contractual IP determination. The conservative publication choice is deliberate: only independently rewritten code and public academic/synthetic examples are distributed.

## Git publication hygiene

The release archive intentionally does **not** contain a `.git` directory. The safest publication path is to initialize a new Git repository from this reviewed tree, so no earlier local objects, deleted files, branches or tags are inherited. If this tree is instead copied into an existing Git repository, that repository's complete history and all refs must be audited separately before publication; reviewing only the working tree cannot establish what remains reachable in prior Git objects.
