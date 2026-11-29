## Summary

<!-- What does this change and why? Link related issues (e.g. "Closes #12"). -->

## Type of change

- [ ] Bug fix
- [ ] New feature or instrument
- [ ] Method change (statistic, null or threshold)
- [ ] Documentation
- [ ] Packaging / CI

## Checklist

- [ ] `ruff check src tests scripts` passes
- [ ] `pytest` passes locally
- [ ] New tests run offline on `assay.core.testing` tiny models (no network)
- [ ] All new randomness takes an explicit seed
- [ ] If interventions or the engine changed: the hook-vs-weights and float64 parity tests still pass
- [ ] If a method changed: `docs/METHODS.md` defines it and the null is attainable
- [ ] `trust_remote_code` stays off by default
- [ ] CHANGELOG.md updated for user-visible changes

## Notes for reviewers

<!-- Anything that needs special attention, benchmark numbers. -->
