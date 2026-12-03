# Security Policy

## Current support and maturity

Goainglys is under active research and development. **Do not assume it is hardened or production-safe solely because a component has an HTTP API, a persistence format or a passing review status.**

The code includes experimental ML, ASR, agent, vector-search and model-registry components. Public builds and benchmark claims require independent verification.

## Reporting vulnerabilities

When reporting a vulnerability that includes sensitive details or a practical exploit, **do not publish credentials, private datasets or exploitation steps in a public issue**. Prefer GitHub's private vulnerability reporting / security advisory flow for this repository when enabled. If it is not enabled, contact the repository owner privately through an already established trusted channel before disclosure. No specific email address is represented or guaranteed here.

Non-sensitive correctness bugs and improvement requests can be filed as ordinary GitHub issues.

A useful report contains the affected commit, component, reproducible input or minimal test case, expected versus observed behavior, impact, and mitigation. Sanitized, nonsecret details are preferred.

## High-priority audit boundaries

- Authentication, authorization, upload size limits, path exposure and integrity in HTTP services
- Races and ownership of caller-provided memory and nested metadata
- Bounded allocation and validation when reading WAL, snapshots and artifacts
- Checksums, fsync, atomic publication and crash fault injection for durable storage
- Third-party dependencies, generated binaries and build provenance
- Privacy risks when model artifacts or conversation records are processed

See tracked persistence and CI work in Issues #7, #8, #11 and #13. A report is not closed merely because a patch was committed; reproducible verification is required.

## Secrets

Never commit live secrets or tokens. Rotate any compromised credential before removing it from working-tree files. Removing secrets from the latest commit does not automatically erase them from repository history.
