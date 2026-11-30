"""CLI for building the optional medical vector index."""

from .vector_store import build_index

if __name__ == "__main__":
    print(build_index())
