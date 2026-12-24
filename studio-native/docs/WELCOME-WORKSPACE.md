# First-open source workspace

Studio starts without a loaded model or fabricated data. A single native welcome surface offers the four supported entry classes before the three-pane atlas opens:

- **Open local model**: opens the actual file picker for stored weights or a supported archive; a shard-index file offers local-weight versus names-only modes.
- **Browse an index**: inspect named tensor and shard membership without needed weight bytes, in a separate catalog.
- **Read an evaluation**: open recorded evidence, without computing a new model trial.
- **Workflow guide**: browse offline prerequisites and distinguish reading, fresh calculation, reviewed proposals and writing new files. Copying a template does not run it.

The welcome's three-plane illustration is labeled schematic, not a fake sample checkpoint. Actual successful file opening replaces the welcome with the authoritative explorer, picked 3D atlas and inspector. Canceling a chooser does not create a loaded model. The narrow layout uses scrollable cards, a readable **File scope** action and deliberate source-title elision with full tooltip/accessibility text; no hidden editor control is created. A real GGUF v2 or v3 is explicitly storage-only, not an eligible target.

Design references considered for workspace hierarchy and recovery include [ParaView's data-centric workflow](https://docs.paraview.org/en/v6.2.1/Tutorials/SelfDirectedTutorial/basicUsage.html), [Mol* focus and selection](https://molstar.org/viewer-docs/making-selections/), and the [Network Graph data-visualization concept](https://dribbble.com/shots/25147704-Network-Graph-Data-Visualization). These are navigation/visual hierarchy references, not a source of copied assets, fabricated graph edges or model metrics.

The [recorded native checks](QA-WELCOME-WORKSPACE.json) cover actual control geometry, real Qt modal cancel/open, authoritative atlas state, and earlier full regression paths at three local scales. Physical desktop perception and the user's subjective aesthetic preference are not measured. No model training, network access or sample weights are needed to open the welcome itself.
