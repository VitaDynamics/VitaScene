# Code map

Start at [the CLI](../vbotscene/cli.py) for public commands and [the scene runner](../vbotscene/author/full_scene.py) for ordering, request limits and stage outputs. The runner accepts a callable that takes messages and tool schemas. [The offline integration test](../tests/test_authoring.py) shows how to exercise the real geometry and publication path with scripted replies.

| Responsibility | Entry points |
| --- | --- |
| Decode video and associate it with calibrated views | [COLMAP importer](../vbotscene/colmap.py), [scan checks](../vbotscene/scan.py) |
| Configure an HTTPS endpoint and validate tool responses | [Client](../vbotscene/author/client.py), [response validation](../vbotscene/author/output_budget.py) |
| Select useful views and generate geometric proposals | [Survey](../vbotscene/author/structure_survey.py), [spatial planning](../vbotscene/author/spatial_plan.py), [boundary graph](../vbotscene/author/predraft_graph.py) |
| Associate visible items and room context | [Inventory](../vbotscene/author/photo_inventory.py), [structural cues](../vbotscene/author/scene_context.py) |
| Edit, compile and review the architecture | [Structure session](../vbotscene/author/structure_first.py), [compiler](../vbotscene/author/structure_compile.py), [revision](../vbotscene/author/structure_revise.py) |
| Retrieve and place furniture | [Catalog](../vbotscene/author/catalog.py), [item session](../vbotscene/author/scene_items.py), [joint geometry](../vbotscene/author/joint_geometry.py) |
| Audit a revision | [Observation coverage](../vbotscene/author/observation_coverage.py), [contacts](../vbotscene/author/contacts.py), [wall protection](../vbotscene/author/wall_guard.py) |
| Export the selected scene | [Draft recovery](../vbotscene/author/draft_recovery.py), [GLB writer](../vbotscene/export.py), [floor plan](../vbotscene/floorplan.py), [room names](../vbotscene/author/room_naming.py) |

## Boundaries to preserve

- Treat a measured surface, an inferred continuation and unknown space separately. Review contradictory views in context before moving or retiring a physical object.
- Use the same scan and calibrated frame when comparing revisions. The survey records the input digest and coordinate transform.
- Keep asset lookup local. Return a short list with IDs, dimensions and mounting information. A match in the catalog alone says nothing about the presence of that item in the capture.
- Preserve incomplete observations in the audit. Only an eligible version can become a finished export. Optional naming runs after selection and cannot change geometry.
