# Maintainer guide

The upstream repository is maintained by [kabbersokhi-boop](https://github.com/kabbersokhi-boop).
External contributions are not accepted. Anyone may inspect the source
and use GitHub's public fork controls when the repository is public.
See the README for licensing status.

For upstream maintenance, follow the [engineering guide](AGENTS.md), run
model-free validation through [CI](.github/workflows/ci.yml), and keep
Tiger Lake and portable results distinct. When reporting performance,
include raw measurements, guard waits, sample counts and aborted runs.
Keep model files, credentials, local paths and build products out of Git.
