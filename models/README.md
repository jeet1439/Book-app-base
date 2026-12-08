# Local models and bibliographic data

## Book detection

`book_regions.int8.onnx` is a CPU version of Geraldine's RF-DETR Nano Bookshelf detector. The source model is pinned to revision `f0c4ef65549e70c65f1b1b97dcdc49b3640aafca`. We converted the weights used by MatMul and Gemm to signed 8-bit integers with ONNX Runtime 1.32.0 dynamic quantization. The resulting model occupies 40,731,324 bytes and uses 384 × 384 RGB input. The detector is licensed under Apache 2.0. [Upstream weights and model card](https://huggingface.co/Geraldine/rf-detr-nano-bookshelf/tree/f0c4ef65549e70c65f1b1b97dcdc49b3640aafca) · [License](LICENSE)

| File | SHA-256 |
| --- | --- |
| Upstream `onnx/rfdetr-nano-bookshelf.onnx` | `843a3f8c182ab0e0bf787843509bf02ed7ecae79bf1e39757044b45cb19845ef` |
| Bundled `book_regions.int8.onnx` | `9ee31ee2ee064ab8c0121d6e79f7d3eaf63ae68f0b50376e972c92a5429e6e29` |

## English text recognition

The included `en_PP-OCRv5_rec_mobile.onnx` is RapidAI's ONNX distribution of PaddleOCR's English mobile text recognizer. Its SHA-256 matches the RapidOCR model registry.

~~~text
c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8
~~~

[Model download](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx) · [RapidOCR model registry](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml) · [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [Apache 2.0 license](LICENSE)

## Title and author reference

`title_reference.tsv.gz` contains 24,894 distinct title and author records. Recognition uses this offline index to compare the lettering on a book with published titles and author credits. The file is a modified compilation distributed under CC BY-SA 4.0. [Compilation license](https://creativecommons.org/licenses/by-sa/4.0/)

- HackerBooks supplies bibliographic title and author fields sourced from Open Library. The input CSV has SHA-256 `790d5b9ec9183e97c3ef198d53ad71e16f018327cc722554a26ade6773306a6d`. [HackerBooks data](https://hackerbooks.org/data/hackerbooks.csv) · [HackerBooks source description](https://hackerbooks.org/about) · [Open Library data terms](https://openlibrary.org/help/faq/using?v=8)
- **Goodbooks-10k** by Zygmunt Zając supplies title and author fields from its 10,000-book table under CC BY-SA 4.0. The input CSV has SHA-256 `4d21d0e0433128657c752e3a3d0405ac0ec11675d6c70c64cb0abf4ab1acb76a`. [Goodbooks-10k data](https://github.com/zygmuntz/goodbooks-10k/blob/master/books.csv) · [License](https://github.com/zygmuntz/goodbooks-10k/blob/master/LICENSE)

The compilation strips trailing numbered-series annotations from Goodbooks titles, separates author names, removes duplicate title/author pairs and stores the sorted records as a gzipped tab-separated file. Both complete input tables were used. The evaluation labels are maintained separately under `benchmarks/`.
