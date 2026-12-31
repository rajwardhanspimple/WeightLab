# Stored matrix connectivity (browser Neurons lens)

Addresses actual #92. Earlier inferred architecture guessed widths and attention/FFN banks, drew synthetic residual links, conflated encoder/decoder equal ordinals and modulo-repeated real coefficients when adjacent matrices did not fit. A local pair [2,3] + [4,1] has exactly ten stored coefficients, no declared execution graph; old view claimed fourteen "exact synapses". The corrected lens is a physical matrix coordinate atlas, not model execution.

## Choose a genuinely defined scope
- **All matrix pages**: independent rank≥2 physical descriptor matrices across the model. Distinct outer slices remain independent. Render all only within the 350,000 coefficient / 32 matrix-slice small-overview bound; otherwise one exact contiguous coefficient window of one matrix slice per page, ≤200,000 positions. Bounded pages expose total declared scope, current actual page and own availability separately. Unknown/missing descriptors do not imply fabricated edges.
- **Physical group**: exact shared storage scope and ordinal, preserving Encoder block0 versus Decoder block0, not numeric layer0 alone. Stored tensor members remain separate. 
- **Selected matrix**: choose actual source tensor and outer index (rank>2); render row and column coordinate positions for the current bounded page. A 1×1 matrix has exactly two coordinate nodes and one coefficient when loaded. A grouped physical coordinate is not a neuron in an inferred runtime.
- **Incident axis**: choose Row or Column and a valid physical coordinate using pointer or explicit keyboard-accessible controls. The current selected tensor and outer index always define the graph. Selecting another source removes old incident-axis identity; same-source actual clicked coefficient preserves explicit physical outer,row,column. Highlight shows only actual finite incident edges on the page, never propagated execution or guessed activation.

Stack/Exploded and six existing visual shapes remain available. These are different layouts of the **same stored coefficient identities**. Color encodes sign/normalized magnitude; optional moving highlight is decorative, not actual traffic. Use the declared ONNX DAG for actual operator/value connections provided by the file; SafeTensors and GGUF have no execution edges merely from names or dimensions.

## Source numeric evidence and view limits
Each edge exists only for that tensor's actual own complete aligned stored block. No other tensor's raw bytes, repeated prefix, arbitrary value callback, missing coordinate, synthetic route, invented skip connection or nonfinite value is promoted to an observed coefficient. Counts state the actual page's declared positions, observed, finite displayed, unavailable and nonfinite omissions; row/column labels are coordinate axes. Hover/pick/incident table expose exact source tensor, outer,row,column and flattened coordinate. Coefficient link click joins to the same physical source inspector, with true row/column address.

F64 and I32/U32 read exact original words directly as Number; I64/U64 retain exact original signed/unsigned decimal labels. If an integer cannot be represented by Number, its visual magnitude uses an explicit approximate projection, not a changed label or fake nonfinite value. F64 large finite values such as 1e100 remain finite, tiny nonzero values remain nonzero in source readout, negative zero kept in labels. GPU normalized colors are only visual. Finite row/column page RMS is calculated with scaled accumulation to avoid overflow. Supported known packed formats use actual own complete block decode; generic raw U8/unverified dtypes and derived WMAP snapshots cannot establish original decoded scalar edges. This does not prove exact real arithmetic inside arbitrary models. Other decoded preview lenses historically use Float32; the separate exact wide-source inspector correction is tracked with actual 3D editor address issue #93. No training.

## Verified controls

Independent raw-source oracle: two unrelated matrices ten actual coefficient links; singleton one; known Encoder0 versus Decoder0; actual rank-three outer0 six observed with four finite/two nonfinite and outer1 six finite. All shape×layout combinations preserve coordinates and edge identities. Source-wide exact controls include near one F64, 1e100, 1e-100, negative zero, maximal finite values, exact signed and unsigned wide integer labels with explicit approximation where needed. Actual browser pointer/keyboard selection, known finite links, source-specific inspector raw bytes, stable incident focus on external tensor and outer changes verified against independent known sources. No original source payload committed.

```sh
node --import tsx --test tests/browser/storage/storedMatrixConnectivity.test.ts tests/browser/formats/codecs.test.ts
npm run typecheck
npm test
npm run build
npm run check-bundle
```

[Scope-specific QA](QA-BROWSER-STORED-MATRIX.json) records exact source/build and current acceptance. Previous canonical tests that specifically asserted fabricated residual links, guessed architecture node counts or modulo-expanded weights now test actual physical dimensions, closed source pages, exact no-edge unhydrated controls, every selected stored coefficient and true incident identities. The original WeightSmith sources and older tests remain byte-for-byte preserved. Neither this scoped view nor separate native physical atlas completes universal architecture inference or arbitrary editing verification.
