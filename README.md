# Synthetic vocabulary drift

Compares the feature-name sets learned independently by two actual
`CountVectorizer(binary=True)` instances. Each output list is sorted. The default
tokenizer lowercases and ignores single-character tokens. An empty vocabulary in
either batch yields only an error object and exit status 1; success exits 0.

All examples are synthetic.

Run in PowerShell with Python 3.11. Create the environment with `python -m venv .venv` and install the recorded versions with `.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`.

```powershell
.\.venv\Scripts\python.exe vocabulary_drift.py
.\.venv\Scripts\python.exe vocabulary_drift.py --before '[]'
.\.venv\Scripts\python.exe -m unittest -v test_vocabulary_drift
.\.venv\Scripts\python.exe check_mutation.py
```

Optional `--before` and `--after` take JSON arrays of synthetic strings. Invalid
JSON or non-string batches produce controlled errors. No files, models, network
services, credentials, or external corpora are loaded by the application.

[Wheel provenance](provenance.txt) records PyPI wheel URLs and hashes. `requirements-lock.txt`
records the resolved environment. Dependency license notices remain inside the
installed distributions. The [upstream reference](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/feature_extraction/text.py) and [BSD 3-Clause license](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/COPYING) are pinned to commit 866c0f51e7560ef0303cbcc5f159df5382ea9e3f. The runtime uses the published scikit-learn 1.9.1 wheel.

Upstream's automated contributions policy requires human understanding, review,
testing, and AI disclosure before submission. No contribution or CLA acceptance
is performed here; the local addition has not been submitted for upstream review.

This work includes code written with the assistance of AI.
The code has **not yet been reviewed** by a human.
