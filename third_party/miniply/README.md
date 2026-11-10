# miniply

Vendored copy of [miniply](https://github.com/vilya/miniply), a compact
C++ PLY parser, embedded directly in this repository instead of being
consumed as a submodule.

- Upstream commit: `1a235c70390fadf789695c9ccbf285ae712416b3`
- License: MIT (see [LICENSE.md](LICENSE.md)); zsplat itself is MIT-licensed.

Only `zsplat/src/Ply.cpp` uses this library. The files are kept byte-for-byte
identical to upstream, so do not reformat them (the repository-wide
clang-format check excludes `third_party/`).
