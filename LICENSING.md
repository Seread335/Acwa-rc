# Licensing scope

## Original ACWA source code

The original source code of ACWA-World in this repository's main branch is
licensed under the [Apache License, Version 2.0](LICENSE), effective 31 December
2026. This includes original application code, reusable algorithms, adapters
and scripts. Copyright ownership remains with the respective copyright holders.
The license permits commercial and noncommercial use, modification and
distribution of the covered source code, subject to its terms. Preserve
applicable copyright, attribution and license notices, including [NOTICE](NOTICE).

## Separate terms and excluded artifacts

The source-code license does not provide a license to third-party models,
training datasets, original recordings, annotations, or model checkpoints.
In particular, the four RC16 learned NPZ checkpoints in
`acwa_world/models/` remain separately governed research artifacts;
no commercial or redistribution permission for those checkpoints is granted
by the new source-code license. See [RC16 data and model terms](DATA-AND-LICENSES.md).
Obtain the necessary rights to the datasets and weights used in any deployment.

Direct AV downloads official pretrained models separately and does not
relicense them. See [Direct AV source notices and terms](direct-av/DATA-AND-LICENSES.md).
Third-party source code and dependencies retain their own licenses and notices.
The ACWA source-code license does not extend to benchmark evidence, third-party
asset manifests, or data and trained weights merely because they reside in
the repository. Any future original model-weight release must state its own
license and provenance.

The license change applies to original ACWA source code on the current main
branch. Historical tags and branches are retained as released; do not interpret
this notice as a blanket relicensing of all archived artifacts. Nothing here
grants rights in a third party's intellectual property or implies endorsement
by a third-party project or dataset provider.
