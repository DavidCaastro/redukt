# Fase 23 — Analytic by-products of the compression pass (2026-12-05)

> **Origin**: the owner dropped the commercial storage goal on 2026-12-05 ("olvidemos lo de hacerlo comercial")
> and asked what else the process can give that other compressors do not, so that the resulting or synthesized
> files can be integrated in parallel into analytics and AI / ML work; then asked to build all of it with
> run-time parameters, at zero cost, decisions delegated.
> **Budget**: $0 (laptop; free Kaggle quota only if a measurement needs it).
> **Labels**: MEASURED (ours), DERIVED, PROJECTED, REPORTED. Sections 1-3 are the plan; results are appended as
> they are measured.

## 1. The idea

To compress, Redukt runs every token of the input through a language model. That pass computes things an
analytics or ML pipeline wants and that today are thrown away:

| # | By-product | What it is | Use |
|---|---|---|---|
| 1 | Surprisal | bits the coder spends on each token (per token, line, segment) | log anomaly detection, corpus quality filtering, drift monitoring |
| 2 | Token stream | the decoder produces BPE token ids before bytes (GPT-NeoX vocabulary, shared with Pythia / Mamba / RWKV-4 Pile) | hand a dataset to training already tokenized; ~4.5x smaller than `uint16` token arrays (DERIVED: 16 bits per token of ~3.7 bytes against ~0.95 bpb) |
| 3 | Segment embedding | mean of the backbone's final hidden vector over a segment | semantic search, clustering, classification without another pass |
| 4 | Independent segments + index | each segment is a self-contained archive | parallel and selective decoding; a query can skip segments by their index entries |
| 5 | Reproducible synthetic text | the arithmetic decoder fed with pseudo-random bits samples exactly from the model | a seed of a few bytes reproduces the same corpus on any machine |
| 6 | Bit-reproducible inference | a digest of every logit vector of the pass | audit, regression tests of deployments, repeatable evaluations |
| 7 | Conditional code length | bits of B after the model has read A, against bits of B alone | similarity, training-free classification, near-duplicate and contamination checks |

None of this is claimed to be absent from every competitor: it has not been checked. ts_zip, as far as its page
says (REPORTED, read 2026-12-05), only delivers the archive.

**Limit**: every by-product costs the same as compressing — one model pass, about 2.5 KB/s through the product
on a T4 (MEASURED) and a few hundred tokens per second on the laptop. It pays only where that pass would be run
anyway (tokenize, score or index a corpus for ML) and the archive comes for free. This does not change the
Fase 20 verdict on storage.

## 2. Design decisions (taken under the delegation)

- **No change to the RDKT format and no change to any archive byte.** PROFILE has no reserved bit left, and the
  reference hashes must hold. Everything is a tap on the lockstep engine (R-100), which already runs N
  independent streams in parallel with output identical to single-file mode, on CPU or through the GPU plugin.
- **Segments are whole RDKT archives inside a container (`RDKS`)** with an index, not a new stream format. Each
  segment decodes alone with the existing decoder. The cost (CM state, header and CRC restart per segment) is
  measured, and the segment size is a run-time parameter. The default segment is 16 KiB, close to the 4096-token
  reset the Mamba family already applies, so the backbone loses nothing extra.
- **Sidecars are plain files other tools read without Redukt**: JSON Lines or CSV for scores, NumPy `.npy` for
  token ids, per-token bits and embeddings. No external crate is needed to write either.
- **Everything is selected at run time** (`--emit`, `--segment-bytes`, `--split`, `--format`, `--jobs`,
  `--seed`, `--temperature`, ...). Nothing is computed unless asked for.
- **Embeddings only where the backbone exposes its hidden vector** (Mamba family on CPU). The plugin and RWKV
  report "not available" rather than a made-up vector.
- **Synthetic text is produced by the real decoder** on a pseudo-random stream (splitmix64 from the seed), so
  reproducibility across machines is the reproducibility the codec already has (Windows == Linux, SIMD ==
  scalar, batch == single; ARM not measured).

## 3. Tasks

| Id | Task | Criterion |
|---|---|---|
| R-131 | Taps in the lockstep engine: code length per token, token ids, hidden-vector mean, logit digest | archives byte-identical with and without taps; unit tests on the mock backbone |
| R-132 | `redukt pack` / `redukt unpack`: `RDKS` container of independent segments + sidecars; whole, range and token decoding in parallel | roundtrip byte-identical; a range decodes only its segments; ratio cost of segmenting measured against the plain archive |
| R-133 | `redukt synth`: synthetic text from a seed (count, length, temperature, prompt) | same seed -> same bytes, any `--jobs`; SIMD == scalar |
| R-134 | `redukt similarity`: conditional against plain code length for one input and several references | number reported; sanity check that a same-source reference scores above a foreign one |
| R-135 | Measurements of usefulness: line surprisal as an anomaly score on labelled logs; segment embeddings separating sources | reported with the classical baseline next to it, whatever the result |

Stop rule: none of these is a product claim. A by-product whose usefulness check fails stays as an option in the
tool and is documented as "not useful as measured".
