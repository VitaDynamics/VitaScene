# Code map

Start at [the CLI](../vitascene/cli.py) for public commands and [the scene runner](../vitascene/author/full_scene.py) for ordering, request limits and stage outputs. The runner accepts a callable that takes messages and tool schemas. [The offline integration test](../tests/test_authoring.py) shows how to exercise the real geometry and publication path with scripted replies.

| Responsibility | Entry points |
| --- | --- |
| Decode video and associate it with calibrated views | [COLMAP importer](../vitascene/colmap.py), [scan checks](../vitascene/scan.py) |
| Configure an HTTPS endpoint and validate tool responses | [Client](../vitascene/author/client.py), [response validation](../vitascene/author/output_budget.py) |
| Select useful views and generate geometric proposals | [Survey](../vitascene/author/structure_survey.py), [spatial planning](../vitascene/author/spatial_plan.py), [boundary graph](../vitascene/author/predraft_graph.py) |
| Associate visible items and room context | [Inventory](../vitascene/author/photo_inventory.py), [structural cues](../vitascene/author/scene_context.py) |
| Edit, compile and review the architecture | [Structure session](../vitascene/author/structure_first.py), [compiler](../vitascene/author/structure_compile.py), [revision](../vitascene/author/structure_revise.py) |
| Retrieve and place furniture | [Catalog](../vitascene/author/catalog.py), [item session](../vitascene/author/scene_items.py), [joint geometry](../vitascene/author/joint_geometry.py) |
| Audit a revision | [Observation coverage](../vitascene/author/observation_coverage.py), [contacts](../vitascene/author/contacts.py), [wall protection](../vitascene/author/wall_guard.py) |
| Export the selected scene | [Draft recovery](../vitascene/author/draft_recovery.py), [GLB writer](../vitascene/export.py), [floor plan](../vitascene/floorplan.py), [room names](../vitascene/author/room_naming.py) |

## Boundaries to preserve

- Treat a measured surface, an inferred continuation and unknown space separately. Review contradictory views in context before moving or retiring a physical object.
- Use the same scan and calibrated frame when comparing revisions. The survey records the input digest and coordinate transform.
- Keep asset lookup local. Return a short list with IDs, dimensions and mounting information. A match in the catalog alone says nothing about the presence of that item in the capture.
- Preserve incomplete observations in the audit. Only an eligible version can become a finished export. Optional naming runs after selection and cannot change geometry.
