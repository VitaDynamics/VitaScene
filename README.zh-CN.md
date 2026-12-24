<h1 align="center">
  <img src="docs/media/VitaScene.gif" width="485" alt="Vbot · VitaScene">
</h1>

<p align="center"><strong>Geometry-Aware Self-Correcting Harness for 3D Reconstruction</strong></p>

<p align="center"><a href="README.md">English</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/VitaDynamics/VitaScene-Assets">🤗 Hugging Face 物件资产库</a> &nbsp;·&nbsp; 整屋场景资产（Coming soon）</p>

VitaScene 把 **3D 重建与多模态 LLM Agent** 结合起来，将带标定信息的室内视频转换为可编辑的三维场景和户型图。

准备好[多模态模型的 API 密钥](docs/api.md)和一段[室内视频](docs/input.md)，开始创作你的第一个 3D 场景吧！

当前版本采用**低模、非写实渲染**。我们先关注户型是否完整、家具是否摆对、通道能否走通。随着应用对视觉细节的需求增加，我们会逐步引入更精细的几何、材质和写实光照。

<p align="center">
  <a href="docs/studio.gif"><img src="docs/studio.webp" alt="示例公寓的墙体高度和日照随视角变化，俯视时显示同一户型的平面图" width="500"></a>
</p>

## 重建流程概览

图中蓝色文字标出需要 LLM 判断的部分，包括跨视角识别物件、推断墙体与开口、选择资产和颜色，以及提出局部修改。VitaScene Harness 负责测量空间、检索资产、联合试摆和导出前的整屋验收。

<p align="center">
  <a href="docs/media/VitaScene-Workflow-LLM-EN.png"><img src="docs/media/VitaScene-Workflow-LLM-EN.webp" alt="从视频到三维场景的六个步骤，包括准备扫描数据、汇集观测、构建户型、摆放物件、复核草稿和导出场景" width="930"></a>
</p>

## 物件与场景资产库

[VitaScene Assets v2.2](https://huggingface.co/datasets/VitaDynamics/VitaScene-Assets) 收录 **1,193 件室内物件**，覆盖 14 个类别，每件物品均附来源和许可信息。

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center">物件资产库</th>
      <th width="50%" align="center">整屋场景预览</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" align="center" valign="top">
        <a href="docs/media/VitaScene-Objects.gif"><img src="docs/media/VitaScene-Objects.webp" width="100%" alt="24 件自制参数化物件旋转展示"></a>
      </td>
      <td width="50%" align="center" valign="top">
        <a href="docs/media/VitaScene-Scenes.gif"><img src="docs/media/VitaScene-Scenes.webp" width="100%" alt="24 套整屋场景旋转展示"></a>
      </td>
    </tr>
    <tr>
      <td width="50%" valign="top"><strong>Lite</strong> 精选 400 件物品。<strong>Standard</strong> 提供全部 1,193 件轻量模型。<strong>Full</strong> 为每件物品另附带材质的模型。</td>
      <td width="50%" valign="top">这 24 套住宅和办公空间由 Vita 的四足机器人 BoBo 采集并完成三维重建。整屋场景文件将单独发布。</td>
    </tr>
  </tbody>
</table>

## 如何用几何观测修正场景

假设一个柜子在正面照片里刚好贴墙，从侧面看却挡住了门。VitaScene 把候选摆位投回多个机位，结合深度、遮挡和行走轨迹检查冲突。

下图以 DeepSeek 为例。模型可以根据检查结果重新判断柜子的类别、尺寸或朝向。Harness 随后重新编译场景，检查门口是否恢复通行，以及修改后的场景是否仍与先前的观测一致。

<p align="center">
  <a href="docs/media/VitaScene-Inference-EN.png"><img src="docs/media/VitaScene-Inference-EN.webp" alt="以 DeepSeek 为例，展示模型如何提出修改，以及 Harness 如何检查几何冲突、场景完整性和多视角一致性" width="930"></a>
</p>

## 先在本地看效果

建议使用 macOS 或 Linux、Python 3.11 及以上版本。多视角几何验收需要支持 C++17 的编译器，可用环境变量 `CXX` 指定。合成视频示例需要 OpenCV 支持 MP4 编解码。

**使用实拍视频时**，建议先选用 [VGGT](https://github.com/facebookresearch/vggt)、[Pi3X](https://github.com/yyfz/Pi3#introducing-pi3x-engineering-update) 或 [LoopMap](https://github.com/facebookresearch/loopmap) 这类前馈重建模型，从有重叠视野的关键帧估计相机位姿并生成点云。模型需单独运行。请保留原视频帧号，按[输入协议](docs/input.md#reconstruct-video-keyframes)整理米制 COLMAP 数据。下方两个示例都可跳过这一步。

```sh
git clone https://github.com/VitaDynamics/VitaScene.git
cd VitaScene
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
vitascene compile examples/studio.json --output work/studio
```

打开 `work/studio/full.glb` 查看全高墙，`low.glb` 查看水平剖切，`plan.svg` 查看户型。编辑 `examples/studio.json` 即可改动门窗和家具。每次运行使用新的输出目录。

也可以生成一段带真值相机位姿的双房间视频，在本地走完采集导入和几何规划。

```sh
python examples/synthetic_capture.py --output work/capture --rooms 2
vitascene prepare --input work/capture --output work/scan
vitascene check --scan work/scan
vitascene plan --scan work/scan --output work/plan
```

检查 `work/plan/structure/run/` 下的 `ground.jpg`、`planes.jpg` 和 `opening.json`，核对平面、地面和首轮机位。这几个步骤都不调用模型。合成扫描和上面的带家具示例是两套独立数据。

## 用自己的视频重建

**输入必须采用米制尺度，世界坐标 Z 轴向上。** 准备去畸变的 MP4、[COLMAP 相机和位姿](https://colmap.github.io/format.html)、帧索引表，建议同时提供与视频逐像素对齐的米制深度。单目重建可用实测相机位置做 [COLMAP 尺度对齐](https://colmap.github.io/faq.html#geo-registration)，双目或 RGB-D 可通过已标定的设备获得尺度参考。只有稀疏点时，可用于检查配准和初步观测，整屋重建容易缺墙或漏物品。详见[输入协议](docs/input.md)。

换成自己的输入目录，依次执行 `prepare`、`check`、`plan`。先用一段实测距离复核尺度，并检查地面方向和图像配准。

当前几何工具对主墙方向和地面高度敏感。建议把主要墙面与 XY 轴对齐，并将地面设在 Z = 0 附近。如果规划结果里没有连续墙面或近场观测，先检查标定和深度，再调用模型。

### 接入模型

VitaScene 使用标准 **Chat Completions** 接口。客户端向 `{base_url}/chat/completions` 发送 HTTPS POST 请求，正文为 JSON，鉴权头为 `Authorization: Bearer <API_KEY>`。服务需支持图像输入和原生工具调用。

我们推荐 [DeepSeek-V4.1-Flash-1214](https://api-docs.deepseek.com/news/news261214/)。[官方 API](https://api-docs.deepseek.com/) 使用 `deepseek-flash`。使用其他兼容服务时，请填写对应的服务地址和模型 ID。

将密钥保存在环境变量 `DEEPSEEK_API_KEY` 中。`--api-key-env` 接收变量名。无需创建配置文件或密钥文件。[查看 HTTP 请求、响应和可选配置](docs/api.md)。

执行下方命令会向指定服务发送选中的实拍、几何摘要、资产匹配结果和工具预览。请确认有权分享这些数据，调用可能产生费用。

```sh
vitascene build --scan work/scan --output work/result \
  --base-url https://api.deepseek.com \
  --model deepseek-flash --api-key-env DEEPSEEK_API_KEY \
  --send-images --max-requests 34
```

请求上限包含重试。默认尝试给分间取中文名，加 `--no-room-names` 可跳过。成功后从 `work/result/items/export/` 读取 `full.glb`、`low.glb` 和 `plan.svg`，通过 `selection.json` 查看选稿与未决项。诊断稿需要单独复核，详见[输出说明](docs/outputs.md)。

## 后续计划

- 扩展可检索的物品资产库，补齐尺寸、安装方式和朝向信息。
- 发布可以直接使用的住宅和办公室整屋场景资产库。
- 持续改进建图能力，重点提升墙体连续性、分间准确度和局部遮挡下的物品补全。
- 通过选取更有效的机位、减少重复查询，降低推理成本。
- 按应用需求提升几何与材质细节，逐步支持写实渲染。

## 资产来源与致谢

感谢以下创作者和数据集团队。我们沿用已有低模，并将选定的高精度模型转换为轻量代理，用于场景重建与交互预览。

- **[Kenney Furniture Kit 2.0](https://kenney.nl/assets/furniture-kit)** 提供随仓库分发的低模家具。
- **[Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html)** 提供商品模型。我们对选用的网格做了简化，并降低了贴图分辨率。感谢 Amazon.com 和 UC Berkeley 的数据集团队。
- **[Sand3D](https://sandflow.ai/sand3d/)** 由 Sandflow 提供。我们使用部分高模生成低模代理。[数据集](https://huggingface.co/collections/Sandflow/sand3d-datasets) · [GitHub](https://github.com/Sandflow-ai/sand3d)
- **NVIDIA** 的 [SimReady](https://huggingface.co/datasets/nvidia/simready-assets) 和 [USDCraft-10K](https://huggingface.co/datasets/nvidia/USDCraft-10K) 为扩展库提供了部分物品。我们提取静态几何，简化网格并处理材质。

<a id="citation"></a>

## 引用 VitaScene

如果本项目对你的研究有帮助，欢迎引用 [VitaDynamics/VitaScene](https://github.com/VitaDynamics/VitaScene)。可下载 [BibTeX](VitaScene.bib) 或 [CITATION.cff](CITATION.cff)。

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

## 许可协议

VitaScene 采用 Apache 2.0 许可证发布。第三方资产遵循各自的许可协议，详见[第三方声明](THIRD_PARTY_NOTICES.md)。

---

<p align="center"><a href="docs/input.md">输入协议</a> &nbsp;·&nbsp; <a href="docs/api.md">模型接口</a> &nbsp;·&nbsp; <a href="docs/outputs.md">输出说明</a> &nbsp;·&nbsp; <a href="docs/code-map.md">代码导航</a> &nbsp;·&nbsp; <a href="#citation">引用</a></p>
