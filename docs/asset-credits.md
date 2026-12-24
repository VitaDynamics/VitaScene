# Asset credits

VbotScene uses lightweight 3D assets to represent objects in reconstructed scenes. We thank the original creators and dataset teams. Source assets and derived meshes retain their respective terms.

## Included with the code

[Kenney Furniture Kit 2.0](https://kenney.nl/assets/furniture-kit) by Kenney supplies 140 ready-made low-poly models. The [original notice](../vbotscene/assets/Kenney-License.txt) accompanies the kit under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The starter catalog also contains 83 parametric templates.

## Additional sources used in asset development

**[Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html).** Product data and images © Amazon.com. We centered selected models on their bases, simplified geometry, downsampled textures, separated color regions and recomputed some normals for low-poly previews. See [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and [Collins et al., CVPR 2022](https://arxiv.org/abs/2110.06199).

Dataset, archive and benchmark credits go to Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang and Tomas Yago-Vicente at Amazon.com, and Jasmine Collins, Shubham Goel and Jitendra Malik at UC Berkeley.

**[Sand3D](https://sandflow.ai/sand3d/) by Sandflow.** We used selected high-resolution models to create low-poly proxies. See the [dataset collection](https://huggingface.co/collections/Sandflow/sand3d-datasets) and the [Sand3D GitHub repository](https://github.com/Sandflow-ai/sand3d). This credit covers project-level asset preparation. The scene gallery inventory does not identify individual Sand3D models.

**NVIDIA.** We converted selected [SimReady](https://huggingface.co/datasets/nvidia/simready-assets) assets to static, simplified meshes and resampled their textures. We extracted static geometry from [USDCraft-10K](https://huggingface.co/datasets/nvidia/USDCraft-10K), simplified it and baked material properties. See the [SimReady license](https://creativecommons.org/licenses/by/4.0/) and [USDCraft-10K dataset card](https://huggingface.co/datasets/nvidia/USDCraft-10K).

## Gallery provenance

The object gallery shows 24 original parametric designs. The 24 reconstructed scenes show earlier results from a separate research catalog. The [scene credit ledger](scene-credits.csv) lists the external templates identified in those scenes, with source links and processing notes. The ledger identifies historical Kenney matches by template ID. The gallery does not distribute the external model files.

[Back to VbotScene](../README.md)
