# Model-native classifier readouts

This optional interface stores an encoder's original scores and native feature tensors alongside a previously verified audiovisual memory catalog. It does **not** perform classifier inference, determine identities, calibrate probabilities, or translate features into language-model tokens. The caller is responsible for valid model/source provenance and the ordered class ontology.

## Input contract

A local NumPy .npz produced by the caller's real inference must contain:

| Key | Shape and type | Meaning |
|---|---|---|
| span_us | N×2 int64 | Existing AV interval, half-open, source-relative microseconds |
| support_us | N×2 int64 | Actual observed portion inside the interval, half-open |
| available_us | N int64 | Time when the result is available; not before interval end |
| scores | N×C finite native floating | Original ordered classifier outputs |
| feature_* | N×... native numeric | Optional original model latent arrays |

The ordered JSON label list has C unique nonempty strings. Select the actual native score kind: logit, probability, similarity or score. The input's declared source and model SHA-256 identities are preserved; the caller attests their origin. ACWA checks the package integrity, not the truth of the model's predictions. No quantization or automatic multimodal fusion takes place.

From the repository root, with a previously bound AV catalog at `world/catalog` and a real local inference package:

```sh
python perception-core/classifier_session.py ingest output.npz world/readouts/audio-model \
  --source-sha "$SOURCE_SHA" --model-sha "$MODEL_SHA" \
  --encoder "$ENCODER_ID" --modality audio --score-kind probability \
  --labels-json labels.json
python perception-core/world.py bind world --catalog catalog --readout readouts/audio-model
python perception-core/classifier_session.py inspect world/readouts/audio-model
python perception-core/world.py query world requests.json
```

Use a fresh world binding if an existing world manifest differs. Preserve existing single and catalog arguments when binding. Each overlay must match the exact source, modality, intervals and clock of the AV base. Add separate `--readout` arguments for different model identities. Query only within recorded support with an explicit available-as-of time.

In Python, use `World.query` with keys `op="class_scores"`, `source_sha`, `model_sha`, `encoder`, `modality`, `clock="source-relative microseconds"`, `at`, `asof`, and optional `top`. Results include the time interval, actual support, availability, score kind, stable ranked classes and original score digest. `World.classifier_native(source, model_sha, modality, encoder, at, asof)` returns read-only exact original numeric arrays. Unknown source/model/clock, missing support or early availability returns unknown; the API never substitutes a different classifier.

The source-only verification used actual EPIC-SOUNDS pretrained Auditory SlowFast evidence. See [Evaluation](EVALUATION.md) for measured limits. Third-party models and recordings are not bundled and retain their own licensing.
