# Prepare a video and a metric COLMAP reconstruction

VitaScene expects a video with calibrated poses in a shared, **Z-up world measured in metres**. Prepare the scan locally before starting reconstruction.

~~~sh
vitascene prepare --input capture --output scan
vitascene check --scan scan
~~~

Use a fresh output directory. The first command decodes selected video frames, converts cameras and depth, and reports measurement coverage. The second checks the prepared arrays and images. Both run offline. Supply poses, gravity alignment and metric scale upstream.

## Reconstruct video keyframes

If you already have calibrated poses and depth or sparse tracks, skip to the [capture directory](#capture-directory). Otherwise, extract overlapping keyframes and keep their original video indices. Run one model separately and check the terms for the weights you choose.

- [VGGT](https://github.com/facebookresearch/vggt#exporting-to-colmap-format) includes `demo_colmap.py` for exporting camera parameters and 3D points to COLMAP.
- [Pi3X](https://github.com/yyfz/Pi3#introducing-pi3x-engineering-update) can use known intrinsics, poses or depth. Its scale estimate is approximate. Invert its camera-to-world poses when writing COLMAP extrinsics.
- [LoopMap](https://github.com/facebookresearch/loopmap) refines camera poses and geometry over multiple passes. Its `loopmap-export-colmap` tool writes a binary COLMAP model.

**Keep the per-view data.** A standalone PLY point cloud lacks the camera and frame associations that VitaScene needs. For each selected frame, retain aligned depth or COLMAP observations linked to 3D points. If the model resized or cropped the images, match the intrinsics, depth and video to the same pixel grid. Check scale against a measured distance and align the floor before import.

## Capture directory

~~~text
capture/
├── video.mp4
├── frames.csv
├── sparse/
│   └── 0/
│       ├── cameras.txt
│       ├── images.txt
│       └── points3D.txt       # required only without depth/
└── depth/                     # optional, recommended
    ├── 000000.npy
    └── 000018.npy
~~~

Use one consistent [COLMAP sparse model format](https://colmap.github.io/format.html). The equivalent binary files are supported. If `cameras.bin` is present, all model files are read as binary. Additional rig and frame files are ignored. Use the per-image world-to-camera poses exported in the images file.

### Prepare the metric frame

1. Register overlapping keyframes and export **undistorted** images and cameras. The importer accepts the COLMAP models `PINHOLE` and `SIMPLE_PINHOLE`. If using [COLMAP tools](https://colmap.github.io/cli.html), run `image_undistorter` as needed. Apply the same undistortion and crop to the video and aligned depth.
2. Establish a local frame with the floor horizontal and positive Z pointing up. For a monocular reconstruction, use known metric camera positions with COLMAP's `model_aligner` or fit a similarity transform from measured reference points. With one known distance, the scale factor is the measured metres divided by the reconstructed distance. Obtain orientation separately from gravity or a level floor. Transform all camera poses and landmarks together. Scale any depth computed in the original reconstruction units by the same factor. Depth already measured in metres needs no rescaling.
3. Check one independent distance and inspect a few reprojections. A numerically valid reconstruction can still have the wrong scale or orientation. Validate this upstream before using room dimensions or clearance estimates.

For new captures, a calibrated stereo or RGB-D rig gives a physical reference. One option for pose estimation is [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) with stereo or RGB-D input. Convert its poses to the COLMAP convention and align gravity before import. With a monocular camera, [COLMAP geo-registration](https://colmap.github.io/faq.html#geo-registration) against known camera centres and a separately checked measured length is a practical alternative. These upstream tools run separately from VitaScene.

### Map video frames explicitly

Use UTF-8 CSV with the exact header below. Each row selects one registered image by its full COLMAP name.

~~~csv
image_name,frame_index
frames/view001.jpg,0
frames/view002.jpg,18
~~~

- Number frames from zero in decoded video order. COLMAP image IDs and frame timestamps play no role in this mapping.
- Names and frame indices must both be unique. A subset of registered images is fine. The importer sorts the selection by frame index.
- All selected frames must have one resolution matching their camera width and height. The decoder disables metadata rotation. Encode pixels in the calibrated orientation. Avoid changes to aspect ratio, crop or stabilization after calibration.
- Use an MP4 codec available in the local OpenCV build. The importer decodes up to the last selected frame. Use a representative keyframe subset to control memory usage.

COLMAP stores the Hamilton quaternion and translation for **world to camera**. For rotation R and translation t, the prepared camera has rotation Rᵀ and centre −Rᵀt. Camera axes point right, down and forward. The importer subtracts 0.5 from both principal point coordinates to convert the [COLMAP pixel convention](https://colmap.github.io/faq.html) to integer pixel centres. Leave COLMAP intrinsics unchanged in the input.

## Choose the depth source

**Aligned depth.** When `depth/` exists, supply one floating-point NumPy array per selected video frame. Use the original frame index padded to six digits, such as `depth/000018.npy`. The shape must be `(height, width)`. Each element is camera-space Z in metres at the corresponding pixel. Convert radial ranges to axial depth first. For a unit viewing ray, multiply its range by the ray's Z component. Store unknowns as zero or NaN. Nonpositive and nonfinite samples are invalid. Both sides of a horizontal or vertical depth jump greater than 5% of the smaller valid depth are masked.

Use registered RGB-D measurements or [multi-view stereo](https://colmap.github.io/tutorial.html) computed from the calibrated images. Convert external depth formats to the required arrays and verify pixel registration before import. A missing or malformed selected depth file stops the import.

**Sparse tracks.** Omit the entire depth directory to use the `points3D` file. For each image the importer projects only landmarks referenced by that image's keypoints. It discards points behind the camera or outside the image and retains the nearest depth per pixel. Unmeasured pixels remain unknown. Sparse tracks can support camera checks and initial inspection. They provide limited surface coverage for floor estimation, wall continuity and object placement. Prefer aligned dense depth for whole-room generation.

## Inspect the prepared scan

~~~text
scan/
├── scan.npz
├── metadata.json
└── rgb/
    ├── 0000.jpg
    └── 0001.jpg
~~~

The scan is self-contained. The JPEGs use consecutive scan indices in the same order as the arrays. In this example `rgb/0001.jpg` comes from video frame 18.

| Array in scan.npz | Shape | Meaning |
| --- | --- | --- |
| poses | N × 4 × 4 | Camera-to-world rigid transforms |
| K | N × 3 × 3 | Intrinsics for integer pixel centres |
| z | N × H × W | Float32 axial depth in metres |
| valid | N × H × W | Boolean measurement mask |

Check `metadata.json` for the source video indices, dimensions, depth source, overall fraction of valid pixels and valid pixel counts per frame. A frame with zero measured pixels can still supply RGB evidence. Import fails if the entire selection has no valid depth. Empty pixels never establish free space.
