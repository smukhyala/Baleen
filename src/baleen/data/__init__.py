"""Data layer: observation schema, recorder, store, validation, splits, ingestion, manifests.

This package is on the evaluator side of the firewall: it may read ``answer_text`` and
``baleen.core.truth``. Agent components must never import it.
"""
