# Valence and arousal of parliamentary speeches, with an encoder trained from scratch

**Project page, papers and demo: https://jeremydoumeng.github.io/parliament-va-encoder/**

Predicts, for every speech, a valence and an arousal score in [0, 1] (targets `valence_chunks_weighted_mean`
and `arousal_chunks_weighted_mean`, metric: Lin's concordance correlation coefficient).

**No pretrained model, no external labelled data.** Every learned weight (word vectors, tokenizer,
transformer) is trained here on the competition text. Supervision is weak, built from hand-written seed
words and the NRC lexicon features provided with the data.

## Architecture

```
competition text (EN / FR / IT, unlabelled)          provided NRC VAD features
        │                                                     │
        ├── step 1: fastText + SemAxis seed axes ──► ft ──────┤
        │            │ pseudo-labels (5 % extremes)           │
        ├── steps 2-3: SentencePiece 64k + RoBERTa-base MLM   │
        │            │                                        │
        │            ├── step 4-5: fine-tune on pseudo-labels ──► enc (English)
        │            └── step 9: fine-tune on NRC doc targets ◄──┘ ──► dd (all languages)
        │
        └── step 8: equal-weight blend per axis ──► submission
                    V = nrc + enc + dd      A = ft + nrc + dd
```

1. **Seed lexicon scorer (`ft`).** About 35 hand-picked words per pole (V+, V−, A+, A−) in English, French
   and Italian (`encoder/seeds.py`) define two axes in a fastText space trained per language (SemAxis).
   Sentences are scored on those axes (negation flips valence; exclamations, anaphora, imperatives,
   intensifiers and capitals add to arousal). The 5 % most extreme sentences per language and axis become
   pseudo-labels.
2. **Tokenizer.** SentencePiece unigram, 64,000 pieces shared by the three languages, languages sampled
   with p ∝ n^0.3.
3. **Pre-training.** RoBERTa-base (12 layers, 768 hidden, 12 heads), random initialisation, masked
   language modelling (15 %, 80/10/10) on 108 M tokens, 128-token blocks, 3 passes, AdamW lr 5e-4.
4. **`enc` — seed-supervised encoder.** Mean-pooled encoder + 2-output head, masked Huber loss on the
   English pseudo-labels, lr 5e-5, 2 epochs, then one self-distillation round (re-score 30 % of sentences,
   new extremes, fresh head from the pre-trained encoder). Speech score = word-count-weighted mean of
   sentence scores.
5. **`dd` — doc-distilled encoder.** The same pre-trained encoder learns, from the original-language text of
   all 1.29 M training speeches, doc-level targets built from provided data: valence = NRC valence,
   arousal = mean of NRC arousal and the `ft` arousal (z-scored per parliament). Speeches cut into
   128-token chunks, lr 1e-4 (head 10×), batch 256, 1 epoch; held-out r 0.92 on both axes. Inference
   averages chunk predictions weighted by length.
6. **Blend.** Each part is z-scored within its parliament, parts are averaged with equal weights (a missing
   part is skipped), the result is z-scored again and mapped to that parliament's mean and standard
   deviation of the provided NRC feature, then clipped to [0, 1]. No weight is fitted.

## Code

| File | Role |
| --- | --- |
| `encoder/seeds.py` | seed words per pole and language |
| `encoder/common.py` | paths, corpus loading, sentence splitting, negations, structural cues |
| `encoder/model.py` | `VARegressor` (encoder + mean pooling + head), tokenizer, batched prediction |
| `scripts/prep_data.py`, `clean_text.py` | raw CSV → Parquet, text cleaning |
| `scripts/enc_01_lexical.py` | step 1: sentences, fastText, SemAxis scores, pseudo-labels, `ft` |
| `scripts/enc_02_tokenizer.py` | step 2: tokenizer + encoded pre-training corpus |
| `scripts/enc_03_mlm.py` | step 3: masked language model pre-training (resumable) |
| `scripts/enc_04_finetune.py` | step 4: fine-tuning on pseudo-labels + self-distillation |
| `scripts/enc_05_score.py` | step 5: sentence scoring and per-speech aggregation (`enc`) |
| `scripts/enc_06_validate.py` | checks without ground truth: behaviour tests, held-out cues, known groups |
| `scripts/enc_09_docdistill.py` | step 9: doc-distilled encoder (`dd`) |
| `scripts/enc_08_hybrid.py` | step 8: final blend → submission CSV |

## Run

Data (not included) is expected under `$HIPARIS_DATA` (default `~/hiparis-data`); intermediate outputs go to
`$ENCODER_OUT` (default `$HIPARIS_DATA/encoder`). Every step skips itself when its output exists.
Total compute: about 2.5 GPU-hours (one H100 or L4).

```bash
uv sync
python scripts/prep_data.py
python scripts/enc_01_lexical.py --workers 30
python scripts/enc_02_tokenizer.py --workers 30
python scripts/enc_03_mlm.py --size base --epochs 3
python scripts/enc_04_finetune.py --tag en --train-langs en --rounds 1
python scripts/enc_05_score.py --tag en --names x_test_final
python scripts/enc_09_docdistill.py --tag dd
python scripts/enc_08_hybrid.py --v-parts nrc enc@en dd --a-parts ft nrc dd \
    --enc-csv submissions/en_encoder.csv --dd-csv submissions/dd_docdistill.csv \
    --out submissions/final.csv
```
