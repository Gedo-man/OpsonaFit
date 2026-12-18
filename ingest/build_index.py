"""Build the FAISS index and metadata file used by the app.

Example:
  python -m ingest.build_index --out data/index
"""

from pathlib import Path

from ingest.corpus import CORPUS_REGISTRY_PATH, load_chunks, make_checksum, save_checksum
from ingest.processor import build_from_chunk_rows


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", help="output index dir", default="data/index")
    p.add_argument("--model", help="sentence-transformers model", default="all-MiniLM-L6-v2")
    p.add_argument(
        "--registry",
        type=Path,
        default=CORPUS_REGISTRY_PATH,
        help="path to data/corpus_sources.json",
    )
    p.add_argument(
        "--checksum-out",
        type=Path,
        default=None,
        help="where to write the chunk checksum (default: <out>/corpus_manifest.json)",
    )
    args = p.parse_args()

    rows = load_chunks(registry_path=args.registry)
    idx, meta = build_from_chunk_rows(rows, Path(args.out), model_name=args.model)
    # Filename stays corpus_manifest.json so an index built earlier still loads.
    checksum_path = args.checksum_out or Path(args.out) / "corpus_manifest.json"
    save_checksum(make_checksum(rows, embedding_model=args.model), checksum_path)
    print("Index saved to", idx)
    print("Metadata saved to", meta)
    print("Checksum saved to", checksum_path)
    print("Chunks indexed:", len(rows))


if __name__ == "__main__":
    main()
