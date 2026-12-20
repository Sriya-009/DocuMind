# Python 3.14.6 compatibility

The project targets CPython 3.14.6. It includes LangChain integrations, ChromaDB, PyTorch, sentence-transformers, Streamlit and document-format libraries. Their binary wheels and dependency constraints vary by operating system and release.

Run `python check_setup.py`, `python -m pytest -v`, then a live upload → hybrid retrieval → verified answer smoke test on the exact target machine. The repository's static compilation and SQLite-only tests do not establish full dependency compatibility. Cross-encoder and Hugging Face model weights may download on first use. OCR additionally requires the Tesseract executable installed outside pip.

After the target environment passes, create and commit a machine-specific lock file with `pip freeze > requirements-lock-py3146.txt`.


## Lock-file policy
A Python 3.14.6 lock file must be generated only after resolving and testing the complete dependency graph on CPython 3.14.6 and the target operating system. Do not use a `pip freeze` generated on Python 3.13 as a substitute. The current build environment used Python 3.13.5 and lacked LangChain/LangGraph packages, so the V3.4 archive intentionally does not claim to contain a verified 3.14.6 lock file.


V3.4 optionally uses `langgraph-checkpoint-sqlite` for persistent graph state. If the saver package cannot be imported or initialized, the graph falls back to normal synchronous execution and logs a warning. Verify wheel availability for CPython 3.14.6 on the deployment OS before enabling checkpointing.\n


## V3.4 hardening update
The malformed `langgraph` requirement was corrected to `langgraph>=0.4,<2`, with
`langgraph-checkpoint-sqlite>=2.0` on its own valid requirement line. This is a
dependency declaration correction, not proof of a resolved environment. Resolve
and test the complete dependency set on CPython 3.14.6 before creating a lock file.
