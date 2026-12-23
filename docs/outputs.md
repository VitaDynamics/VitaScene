# Working with outputs

Every command uses a new directory. Keep the original scan and all run files together if you need to trace a decision back to an image.

## What counts as a finished reconstruction?

After `vitascene build`, check the process exit code and the root `summary.json` before loading the scene.

| Outcome | How to identify it | What to use |
| --- | --- | --- |
| Audited export | Exit 0 with `items/export/selection.json` and a matching `summary.items.selected` | Use the GLBs, plan and evidence from that same export directory. A selected version of 0 is valid. |
| Diagnostic draft | Exit 3 with `summary.status` equal to `diagnostic` | Read `summary.reason`, `items/diagnostic.json` and the structure review. A diagnostic draft has no accepted whole-scene export. |
| Interrupted or invalid run | Other nonzero exit, missing summary or incomplete files | Inspect the error and any available stage receipts. Start another run in a fresh directory. |

A request limit or an interrupted service may trigger selection of an earlier eligible draft. The harness repeats the final audit in that case. Check `selection.json` for `selected_by`, optional `interruption`, `pending` and `unplaced_instances`. A successful export can still have unresolved objects.

## Build directory

| Path relative to the run | Contents |
| --- | --- |
| `summary.json` | Chosen versions, item statistics, recorded calls, reported token totals and optional naming status |
| `budget.json`, `usage.json` | Limits and request history. Usage depends on the service supplying counts. An absent count does not imply a free call. |
| `input_scale.json` | Declared input units and up axis. The importer assumes a calibrated metric scale. |
| `structure/run/ground.json` | Matrices between the input and local room frames |
| `structure/run/graph.json`, `structure/run/opening.json` | Boundary candidates, initial view IDs and survey context |
| `review/`, `walls/` | Local checks and proposed changes to the structure |
| `items/room_names.json` | Optional Chinese names keyed by room ID. Apply only when status is `accepted` and `rooms_sha256` matches the exact bytes of the exported `rooms.json`. |
| `items/export/` | The selected whole scene and its supporting evidence |

The run directory may contain indoor photographs, derived images and detailed layouts. Review what you share. For a standalone 3D preview, the GLB contains its own geometry and materials.

### Inside items/export

| File | Purpose |
| --- | --- |
| `full.glb`, `low.glb` | Binary glTF 2.0 with full-height or cutaway walls. Component nodes carry metadata such as role and asset identifier. |
| `refined_scene.json` | Editable compiled geometry with object groups, boxes, template placements and openings |
| `structure.json` | Structural intent, boundary descriptions and references |
| `plan.svg`, `rooms.json` | 2D floor plan, room IDs, areas and partition data |
| `selection.json` | Version, selection path, per-item colour counts, coverage and pending issues |
| `evidence.json`, `instance_review.json` | Item IDs, observation references, relationships, retired or unplaced items and audit records |
| `surfaces.json`, `furniture_clearance.json` | Surface matches, unexplained patches and passage reviews |

### Coordinates and references

Scene JSON uses metres with Z up. A box has the form `[x0,y0,z0,x1,y1,z1,"#RRGGBB"]`. Standard template placements use `[asset,x,y,z,width,depth,height,turn]`. The position is the footprint centre at the base. Dimensions are local before rotation. Each positive turn is a quarter turn about +Z.

GLB is Y-up. A room-space point `(x,y,z)` becomes `(x,z,-y)` in the GLB world frame. Apply each node's transform when reading local vertices. Use `room_from_input` for camera-to-room alignment and `input_from_room` for the reverse transform. View IDs are zero-based indices in the prepared scan. Use `metadata.json` in that scan to recover the original video frame numbers.

## Offline commands

- `prepare` produces the [scan bundle](input.md#inspect-the-prepared-scan).
- `check` prints frame count, dimensions and valid depth fraction. It checks the data format and cannot certify physical scale.
- `plan` writes the opening survey and budget with zero API calls. View `structure/run/ground.jpg`, `planes.jpg` and `regions.jpg` before sending images.
- `compile` reads a [layout JSON](../examples/studio.json) and writes `full.glb`, `low.glb`, `scene.json`, `low.json`, `palette.json`, `plan.svg`, `rooms.json` and `audit.json` directly under the output directory. It checks local geometry without reconstructing from photographs. Start from the source layout when editing, so existing openings are only cut once.
