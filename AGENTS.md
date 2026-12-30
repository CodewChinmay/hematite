# Hematite

Read [SKILL.md](SKILL.md) and [the v0.2 contract](docs/ACCEPTANCE-v0.2.md).
Public numerical code belongs in the root Blood package. Keep executable
hosts and native FFI in separate workspace members. Check API changes
against [the examples](examples) and the [consumer tests](Makefile).
Run `blood test` during development and `make verify` before release.
Record numerical and performance decisions in [the log](docs/ENGINEERING.md).
