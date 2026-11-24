# Vendored source scope

Only inference-time components were retained:

- contact diffusion network architecture;
- DDIM sampling and geometric retrieval prior;
- geometry-only PointNet++ feature extraction;
- memory-bank retrieval;
- PointNet++ CUDA extension source.

Training loops, datasets, MANO, hand reconstruction, demos, evaluation scripts,
role/relation graph code and five-finger pose generation were intentionally not
vendored.

Small import/path changes were made in this copy so it behaves as an installed
package and never reaches back into the original workspace.
