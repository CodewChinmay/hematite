# Security

Hematite reads `.npy`, `.npz` and safetensors files, which may come from strangers. A damaged or hostile file must give a typed error. It must never
crash the program, read outside an array or use a lot of memory before it is refused.

If you find a file or an input that breaks this, please
[report it privately](https://github.com/desboisGIT/hematite/security/advisories/new). Include the input or a short program, the Hematite
and Blood versions and your system. Do not open a public issue for it.

We fix the newest release and `main`. Older versions get no fixes. There is no bounty.

Wrong numbers are not a security problem. Please open a [normal issue](https://github.com/desboisGIT/hematite/issues) for them.
