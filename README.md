# indicxlit

English to Indic script transliteration with KenLM reranking. Uses the IndicXlit transformer model locally for candidate generation and a KenLM language model to rerank candidates using context.

## File Structure

```
indicxlit/
├── reranker.py          # Reranker — generates candidates + reranks with KenLM
├── en2indic.py          # En→Indic engine — model path resolution, language selection
├── base_engine.py       # Core engine — preprocessing, postprocessing, beam search output parsing
├── transliterator.py    # Fairseq wrapper — batched inference, decoding
├── utils.py             # Language constants, unicode ranges, normalization helpers
├── hindi_lyrics.klm     # KenLM language model (Hindi)
└── models/              # IndicXlit model weights and dictionaries
    └── en2indic/
        ├── lang_list.txt
        └── v1.0/
            ├── corpus-bin/    # Character dictionaries (dict.hi.txt, dict.bn.txt, ...)
            └── transformer/
                └── indicxlit.pt   # Transformer checkpoint
```

## Requirements

```
torch
fairseq
kenlm
ujson
indic-nlp-library
tqdm
```

Optional (only needed if transliterating Urdu):
```
urduhack
```

Optional (only needed if models are not already downloaded):
```
pydload
```

## How to Run

All examples assume you are in the parent directory of `indicxlit/`.

Set `PYTHONPATH` if fairseq is installed in a virtualenv:
```bash
export PYTHONPATH="/path/to/venv/lib/python3.10/site-packages:$PYTHONPATH"
```

### 1. Reranker (recommended)

Transliterates a full sentence. Each word gets multiple candidates from the model, then KenLM picks the best candidate using surrounding context.

```python
from indicxlit.reranker import Reranker

r = Reranker(lang="hi", beam_width=5, topk=5)
r.transliterate("mera naam indraneel hai")
# → "मेरा नाम इंद्रनील है"
```

**Constructor parameters:**

| Parameter      | Default              | Description                              |
|----------------|----------------------|------------------------------------------|
| `lang`         | `"hi"`               | Target language code                     |
| `beam_width`   | `5`                  | Beam search width for candidate generation |
| `topk`         | `5`                  | Number of candidates per word            |
| `klm_path`     | `hindi_lyrics.klm`   | Path to KenLM `.klm` file               |
| `lm_weight`    | `1.0`                | Weight for KenLM score in reranking      |
| `indic_weight` | `1.0`                | Weight for model score in reranking      |

**`.transliterate()` parameters:**

All of `topk`, `lm_weight`, `indic_weight` can be overridden per call:

```python
r.transliterate("kaise ho", topk=10, lm_weight=1.5, indic_weight=0.8)
```

### 2. Raw candidates (no reranking)

Returns a list of candidates with scores for a single word. No KenLM, no context.

```python
from indicxlit.en2indic import XlitEngineTransformer_En2Indic

xlit = XlitEngineTransformer_En2Indic("hi", beam_width=5, rescore=False)
xlit.translit_word("indraneel", lang_code="hi", topk=5)
# → [
#     {"text": "इंद्रनील", "log2_score": -0.23, "prob": 0.85},
#     {"text": "इन्द्रनील", "log2_score": -1.10, "prob": 0.46},
#     ...
# ]
```

### 3. Sentence transliteration (no reranking)

Transliterates each word independently using the top-1 candidate. No KenLM context.

```python
from indicxlit.en2indic import XlitEngineTransformer_En2Indic

xlit = XlitEngineTransformer_En2Indic("hi", beam_width=5, rescore=False)
xlit.translit_sentence("mera naam indraneel hai", lang_code="hi")
# → "मेरा नाम इंद्रनील है"
```

### 4. Multiple languages

```python
from indicxlit.en2indic import XlitEngineTransformer_En2Indic

xlit = XlitEngineTransformer_En2Indic(["hi", "bn", "ta"], beam_width=4, rescore=False)
xlit.translit_word("namaste", lang_code="bn", topk=3)
xlit.translit_word("namaste", lang_code="ta", topk=3)
```

## Supported Languages

| Code  | Language           | Code  | Language           |
|-------|--------------------|-------|--------------------|
| `as`  | Assamese           | `ml`  | Malayalam          |
| `bn`  | Bangla             | `mni` | Manipuri           |
| `brx` | Boro               | `mr`  | Marathi            |
| `gom` | Goan Konkani       | `ne`  | Nepali             |
| `gu`  | Gujarati           | `or`  | Oriya              |
| `hi`  | Hindi              | `pa`  | Panjabi            |
| `kn`  | Kannada            | `sa`  | Sanskrit           |
| `ks`  | Kashmiri           | `sd`  | Sindhi             |
| `mai` | Maithili           | `si`  | Sinhala            |
|       |                    | `ta`  | Tamil              |
|       |                    | `te`  | Telugu             |
|       |                    | `ur`  | Urdu               |
