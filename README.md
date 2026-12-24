<h1 align="center">
  <img src="docs/media/VitaScene.gif" width="485" alt="Vbot · VitaScene">
</h1>

<p align="center"><strong>Geometry-Aware Self-Correcting Harness for 3D Reconstruction</strong></p>

<p align="center"><a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/VitaDynamics/VitaScene-Assets">🤗 Object assets on Hugging Face</a> &nbsp;·&nbsp; Scene assets (Coming soon)</p>

VitaScene combines **3D reconstruction with a multimodal LLM agent** to turn a calibrated indoor walkthrough into an editable 3D scene and a floor plan.

Grab your [API key](docs/api.md) and [walkthrough video](docs/input.md), then start creating your first 3D scene!

This version uses **low-poly geometry and non-photorealistic rendering**. We focus first on room boundaries, object placement and clear paths through the space. As applications call for more visual detail, we plan to add finer geometry, richer materials and photorealistic lighting.

<p align="center">
  <a href="docs/studio.gif"><img src="docs/studio.webp" alt="A furnished studio example with adjustable wall height, changing sunlight and an overhead floor plan" width="500"></a>
</p>

## Reconstruction workflow

Blue text marks the decisions the LLM makes. It identifies objects across views, infers walls and openings, chooses assets and colors, and proposes edits. The VitaScene harness measures the space, searches the asset library, tests placements together and checks the whole scene before export.

<p align="center">
  <a href="docs/media/VitaScene-Workflow-LLM-EN.png"><img src="docs/media/VitaScene-Workflow-LLM-EN.webp" alt="Six steps from video to scene: prepare the scan, gather evidence, build the layout, place objects, review the draft and export the scene" width="930"></a>
</p>

## Object and scene libraries

[VitaScene Assets v2.2](https://huggingface.co/datasets/VitaDynamics/VitaScene-Assets) includes **1,193 indoor objects** across 14 categories. Each object comes with source and license information.

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center">Object library</th>
      <th width="50%" align="center">Scene library preview</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" align="center" valign="top">
        <a href="docs/media/VitaScene-Objects.gif"><img src="docs/media/VitaScene-Objects.webp" width="100%" alt="24 rotating object models"></a>
      </td>
      <td width="50%" align="center" valign="top">
        <a href="docs/media/VitaScene-Scenes.gif"><img src="docs/media/VitaScene-Scenes.webp" width="100%" alt="24 rotating home and office scenes"></a>
      </td>
    </tr>
    <tr>
      <td width="50%" valign="top"><strong>Lite</strong> includes 400 objects. <strong>Standard</strong> includes all 1,193 lightweight models. <strong>Full</strong> also includes a version of every model with materials.</td>
      <td width="50%" valign="top">BoBo, Vita’s quadruped robot, captured and reconstructed these 24 homes and offices. The scene files will be available separately.</td>
    </tr>
  </tbody>
</table>

## How geometry guides revision

A cabinet may look flush against a wall in one photo yet block a doorway in another. VitaScene projects the proposed placement into multiple views and checks depth, occlusion and the camera path.

The diagram below uses DeepSeek as the LLM agent. It can revise the cabinet’s identity, size or orientation. The harness then rebuilds the scene and checks whether the doorway is clear and the revised scene still matches earlier observations.

<p align="center">
  <a href="docs/media/VitaScene-Inference-EN.png"><img src="docs/media/VitaScene-Inference-EN.webp" alt="Detailed workflow showing how DeepSeek proposes edits and the harness checks geometry, scene completeness and consistency across views" width="930"></a>
</p>

## Try it locally

Use Python 3.11 or newer on macOS or Linux. Camera-based audits require a C++17 compiler (`c++` or `CXX`). The sample capture uses an MP4-capable OpenCV build.

**For your own video**, we recommend a feed-forward reconstruction model such as [VGGT](https://github.com/facebookresearch/vggt), [Pi3X](https://github.com/yyfz/Pi3#introducing-pi3x-engineering-update) or [LoopMap](https://github.com/facebookresearch/loopmap) to estimate camera poses and generate a point cloud from overlapping keyframes. Run the model separately, keep the original frame indices and follow the [input guide](docs/input.md#reconstruct-video-keyframes) to prepare a metric COLMAP model. Both examples below skip this step.

```sh
git clone https://github.com/VitaDynamics/VitaScene.git
cd VitaScene
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
vitascene compile examples/studio.json --output work/studio
```

Edit `examples/studio.json` to change furniture or openings. The command writes `full.glb`, `low.glb`, `plan.svg` and editable JSON under `work/studio/`. Choose a fresh output directory for every run.

To try the capture pipeline offline, generate a two-room walkthrough with known camera poses.

```sh
python examples/synthetic_capture.py --output work/capture --rooms 2
vitascene prepare --input work/capture --output work/scan
vitascene check --scan work/scan
vitascene plan --scan work/scan --output work/plan
```

Inspect `work/plan/structure/run/ground.jpg`, `planes.jpg` and `opening.json` for geometry and selected views. All four steps run locally. The furnished studio and the synthetic scan are separate examples.

## Reconstruct a capture

**Start with a metric, Z-up reconstruction.** Supply an undistorted MP4, a [COLMAP model](https://colmap.github.io/format.html), an explicit image-to-frame CSV and preferably aligned depth in metres. A monocular reconstruction needs a physical scale reference. Use [COLMAP alignment](https://colmap.github.io/faq.html#geo-registration) with measured camera positions or a calibrated stereo or RGB-D workflow. [Input guide](docs/input.md) covers binary and text models, pixel conventions and sparse-track limitations.

For a real capture, repeat `prepare`, `check` and `plan` with your input directory. Check a measured distance, frame alignment and ground orientation before starting a paid run.

The current geometry tools work best when major walls follow the X and Y axes and the floor is near Z = 0. If the plan has no continuous wall candidates or usable near-field observations, check alignment and depth before calling the model.

### Connect a model

VitaScene uses the standard **Chat Completions** API. The client sends JSON via HTTPS `POST {base_url}/chat/completions` with the header `Authorization: Bearer <API_KEY>`. The endpoint must accept images and native tool calls.

We recommend [DeepSeek-V4.1-Flash-1214](https://api-docs.deepseek.com/news/news261214/). Its [official API](https://api-docs.deepseek.com/) uses `deepseek-flash`. For other compatible providers, use their base URL and model ID.

Store your key in the `DEEPSEEK_API_KEY` environment variable. Pass the variable name to `--api-key-env`. Both the configuration file and the key file are optional. See the [HTTP example and configuration options](docs/api.md).

The command below sends selected photos, geometry summaries, asset matches and tool previews to the specified service. Confirm you can share this data. Requests may incur charges.

```sh
vitascene build --scan work/scan --output work/result \
  --base-url https://api.deepseek.com \
  --model deepseek-flash --api-key-env DEEPSEEK_API_KEY \
  --send-images --max-requests 34
```

The cap includes retries. Use `--no-room-names` to skip optional Chinese room labels. On success, open `work/result/items/export/full.glb` or `low.glb` and read `selection.json` for unresolved observations. A diagnostic draft can contain useful geometry even when the final audit fails. [How to distinguish exports from drafts](docs/outputs.md).

## Coming soon

- A larger searchable object library with dimensions, mounting and orientation metadata.
- Ready-to-use furnished scenes for entire homes and offices.
- More continuous wall networks, more reliable floor plans and stronger recovery of partially visible objects.
- Lower inference cost through better view selection and fewer redundant requests.
- Introduce photorealistic rendering for applications that need it.

## Asset acknowledgments

We thank the following creators and dataset teams. We use existing low-poly models directly and convert selected high-resolution assets into lightweight proxies for reconstruction and interactive previews.

- **[Kenney Furniture Kit 2.0](https://kenney.nl/assets/furniture-kit)** supplies the low-poly furniture bundled with VitaScene.
- **[Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html)** provides product models. We simplified selected meshes and downsampled textures. We thank the dataset teams at Amazon.com and UC Berkeley.
- **[Sand3D](https://sandflow.ai/sand3d/) by Sandflow** provided selected high-resolution models that we converted into low-poly proxies. [Datasets](https://huggingface.co/collections/Sandflow/sand3d-datasets) · [GitHub](https://github.com/Sandflow-ai/sand3d)
- **NVIDIA** provides [SimReady](https://huggingface.co/datasets/nvidia/simready-assets) and [USDCraft-10K](https://huggingface.co/datasets/nvidia/USDCraft-10K). We extracted static geometry, simplified meshes and adapted materials.

<a id="citation"></a>

## Cite VitaScene

If you use [VitaDynamics/VitaScene](https://github.com/VitaDynamics/VitaScene) in your research, please cite the software using [BibTeX](VitaScene.bib) or [CITATION.cff](CITATION.cff).

~~~bibtex
@software{vitadynamics2026vitascene,
  author       = {Rao, Tong and Zhang, Zhihao and Li, Keyu and
                  Wang, Yuntian and Qin, Hailong and Yu, Yinan},
  title        = {{VitaScene}: Geometry-Aware Self-Correcting Harness for 3D Reconstruction},
  organization = {VitaDynamics},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/VitaDynamics/VitaScene}
}
~~~

## License

VitaScene is released under the Apache 2.0 License. Third-party assets are subject to their respective licenses. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for details.

---

<p align="center"><a href="docs/input.md">Input</a> &nbsp;·&nbsp; <a href="docs/api.md">Model API</a> &nbsp;·&nbsp; <a href="docs/outputs.md">Outputs</a> &nbsp;·&nbsp; <a href="docs/code-map.md">Code map</a> &nbsp;·&nbsp; <a href="#citation">Cite</a></p>
