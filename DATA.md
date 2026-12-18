# Data

**Dataset:** BEIR SciFact, test split (300 queries) over a corpus of 5,183 scientific abstracts.
The archive is downloaded by `scripts/get_data.sh`, which checks its md5 before extraction. The data
is not committed to this repository (`data/` is in `.gitignore`).

**Credits and licences** (copied from the dataset's attribution notes):

- SciFact: David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan and
  Hannaneh Hajishirzi, *Fact or Fiction: Verifying Scientific Claims*, 2020.
  Original repository: https://github.com/allenai/scifact
- Claims and evidence annotations: CC BY 4.0. Abstract corpus: S2ORC, ODC-By 1.0.
  Original licence: https://raw.githubusercontent.com/allenai/scifact/master/LICENSE.md
- BEIR retrieval conversion: https://github.com/beir-cellar/beir
- Public archive: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
  - md5 `5f7d1de60b170fc8027bb7898e2efca1`
  - sha256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`

**Use limits:** the relevance judgments measure whether a retriever finds the abstracts annotated as
evidence. They do not measure whether a scientific claim is true, and this project is not medical advice.

**Reranker model:** `cross-encoder/ms-marco-MiniLM-L6-v2` at revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`. It is not downloaded by any script here. Its four files
are checked by size and sha256 (`evalgate/reranker.py`). Its licence is the one published with the model.
