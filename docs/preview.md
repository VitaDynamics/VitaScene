# Reproduce the studio animation

The [README animation](studio.gif) shows one [authored apartment](../examples/studio.json) from two viewpoints. The walls rise from 0.49 m to 2.85 m and fall again under a moving sun. The camera then turns straight down. At that angle, an [illustrated floor plan](../examples/studio-plan.svg) aligns with the 3D scene. The camera returns to its starting view in a 9.6-second loop.

The illustration uses the same 8.90 × 7.00 m footprint, openings and furniture positions as the example. It was drawn for this animation. The compiler produces its own `plan.svg` with room boundaries and measurements. For a different layout, update the illustration and camera framing together.

## Render a loop

The [Blender script](../examples/render_studio.py) uses an orthographic camera, a directional light and soft fill. It cuts the studio's axis-aligned wall, trim and glass panels horizontally while leaving the furniture intact. The [encoder](../examples/encode_studio.sh) blends in a [raster copy of the plan](../examples/studio-plan.png) during the overhead view. Blender and FFmpeg are only needed to reproduce this animation.

Run these commands from the repository root with VitaScene installed, Blender 5.2 and FFmpeg 7.1 with libx264 on your path. The renderer skips existing frames, so use a new directory when changing the scene or camera.

```sh
vitascene compile examples/studio.json --output work/showcase
blender --background --factory-startup --python-exit-code 1 \
  --python examples/render_studio.py -- work/showcase/full.glb work/frames
sh examples/encode_studio.sh work/frames work/loop
```

Open `work/loop/studio.gif` (500 × 400) or `work/loop/studio.mp4` (900 × 720). Both use 192 frames at 20 fps. The GIF repeats automatically. Enable repeat in your video player for the MP4.

For a quick framing check, append `0 43 100 191 192` to the Blender command. Frame 192 samples the start of the next cycle. The encoder uses only frames 000 through 191 so the start pose plays once at each loop boundary. Run the full render before encoding.
