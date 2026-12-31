# Evaluation — source preview 0.1 (2027-01-01)

All results below are retrospective regression on previously exposed real benchmark data, not independent held-out accuracy claims. No synthetic inputs or new training during the integration, except exact deterministic reconstruction of the prior video bridge from its original real TRAIN set. No raw data or learned ACWA checkpoints accompany this public source release.

## Direct raw file integration (e304)

| Measurement | Result |
|---|---:|
| Original verified source files | 18 (6 videos, 12 audio recordings) |
| Exact byte hashes against previous publisher receipts | 18/18 (each downloaded twice) |
| Source bytes | 51,094,995 |
| Actual decoded video frames / frame selections | 3,590 / 48 |
| Actual audio PCM samples | 2,646,000 |
| Stored native arrays / bytes | 180 / 19,057,888 |
| Exact native pooled vector vs prior real cache | 18/18 |
| Exact LLM outputs and full-vocabulary hashes vs matched prior cache | 18/18 |
| Exact cache replay after raw media and encoder paths removed | 18/18 |
| Video canonical free-word prefix correct | 5/6 |
| Audio canonical free-word prefix correct | 7/12 |
| CPU raw file ingest including encoder loads | 18.05 s |
| CPU raw ingest peak RSS | 1,209 MiB |
| CPU LLM cache replay (18 queries, incl. model load and cache audit) | 3.60 s |

Source encoders: official Microsoft XCLIP base patch32 (196,585,729 params); official LAION CLAP2-XXS (27,293,041 params). Their weights were unchanged. Audio waveform is directly encoded without ASR. Native final audio and video hidden representations are retained; each video window still samples 8 real frames because that is the frozen encoder's expected input. The standalone public CLI was run on one actual video and one actual audio file; its pooled tensors and locally supplied private checkpoint outputs exactly matched the integrated runtime.

## Blind untrimmed timeline diagnostic (e304)

Two predetermined previously exposed videos, 919 actual frames decoded, 27 full 2-second windows at 1-second stride, 216 actual frame selections, 34,950,496 native bytes. No target annotation used at ingest or query; annotations opened for scoring after replay. All 27 query outputs replayed exactly after hiding original video and encoder. CPU timeline ingest 12.98 s. Strict top-1 localization (IoU ≥ 0.5) **0/2**, top-3 1/2. The correct action was often predicted outside its annotated interval (annotations may not be exhaustive). This demonstrates functional timeline memory, **not reliable temporal understanding**.

## Frozen LLM integration (e303)

One SmolLM2-135M text-only base (134,515,008 parameters, exact upstream BF16 expanded to FP32), video 1,182,976 learned bridge params, audio 259,648, spatial 75,008, total 1,517,632 learned bridge params. No additional base parameters changed. Feature encoders not counted in LLM params.

| Previously tested regression | Correct |
|---|---:|
| Video canonical prompt | 10/12 |
| Audio canonical prompt | 59/85 |
| Typed spatial relations on YCB | 462/462 |
| Typed spatial relations on HomebrewedDB | 471/634 (546 covered) |

397 typed records, 374 observed and 23 explicit unknown; all 7,501 full-vocabulary rows and generated outputs reproduced exactly after original feature inputs were hidden in the same runtime. The 634 external spatial questions included 88 without sufficient observations; a correct language decoder does not repair inaccurate geometry. Actual general reasoning improvements have not been demonstrated. Audio alternate prompt accuracy is markedly weaker than canonical.

Primary source provenance: [Perception Test](https://github.com/google-deepmind/perception_test), [ESC-50](https://github.com/karolpiczak/ESC-50), [BOP](https://bop.felk.cvut.cz/datasets/), [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), [XCLIP](https://huggingface.co/microsoft/xclip-base-patch32), [CLAP2-XXS](https://huggingface.co/laion/clap2-xxs-audioxl-s1B). Source terms apply separately; this public release does not redistribute benchmark media or derived weights.
