"""Persistence: Parquet (zstd) for raw observation/truth logs, CSV for summaries.

``load_evaluations`` is the training loader. It reads ONLY the observation table and only
answer-free columns, so truth columns and answer text can never reach a training set.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from baleen.core.seeding import stable_hex
from baleen.core.types import Candidate, Evaluation, Phase, Split
from baleen.data.schemas import ObservationRecord, TruthRecord

OBSERVATION_SCHEMA: dict[str, pl.DataType] = {
    "observation_id": pl.String(),
    "run_id": pl.String(),
    "unit_id": pl.String(),
    "env_id": pl.String(),
    "env_family": pl.String(),
    "split": pl.String(),
    "is_synthetic": pl.Boolean(),
    "episode_id": pl.String(),
    "question_id": pl.String(),
    "question_text": pl.String(),
    "phase": pl.String(),
    "kind": pl.String(),
    "query_index": pl.Int64(),
    "logical_clock": pl.Int64(),
    "timestamp": pl.String(),
    "input_string": pl.String(),
    "origin": pl.String(),
    "parent_ids": pl.List(pl.String()),
    "accepted": pl.Boolean(),
    "answer_id": pl.String(),
    "answer_text": pl.String(),
    "reward": pl.Float64(),
    "duplicate": pl.Boolean(),
    "budget_remaining": pl.Int64(),
    "terminal": pl.Boolean(),
    "policy_name": pl.String(),
    "policy_version": pl.String(),
    "model_checkpoint": pl.String(),
}

TRUTH_SCHEMA: dict[str, pl.DataType] = {
    "observation_id": pl.String(),
    "canonical_id": pl.String(),
    "canonical_text": pl.String(),
    "raw_reward": pl.Float64(),
    "credited_reward_true": pl.Float64(),
    "duplicate_true": pl.Boolean(),
    "reward_revealed": pl.Boolean(),
}

# The only observation columns the training loader reads.
_LOADER_COLUMNS: list[str] = [
    "env_id",
    "split",
    "phase",
    "kind",
    "question_id",
    "question_text",
    "input_string",
    "origin",
    "parent_ids",
    "accepted",
    "reward",
    "logical_clock",
]

SUMMARY_KEYS: list[str] = ["split", "phase", "kind", "env_family"]


def observations_frame(records: Sequence[ObservationRecord]) -> pl.DataFrame:
    rows = []
    for record in records:
        row = record.model_dump()
        row["parent_ids"] = list(record.parent_ids)
        rows.append(row)
    return pl.DataFrame(rows, schema=OBSERVATION_SCHEMA)


def truth_frame(records: Sequence[TruthRecord]) -> pl.DataFrame:
    rows = []
    for record in records:
        rows.append(record.model_dump())
    return pl.DataFrame(rows, schema=TRUTH_SCHEMA)


def summarize_observations(observations: pl.LazyFrame) -> pl.DataFrame:
    """Counts per (split, phase, kind, env_family) for the CSV summary."""
    return (
        observations.group_by(SUMMARY_KEYS)
        .agg(
            pl.len().alias("n"),
            pl.col("accepted").fill_null(False).cast(pl.Int64).sum().alias("n_accepted_observed"),
            pl.col("reward").is_not_null().cast(pl.Int64).sum().alias("n_reward_revealed"),
            pl.col("terminal").fill_null(False).cast(pl.Int64).sum().alias("n_terminal"),
            pl.col("episode_id").n_unique().alias("n_episodes"),
        )
        .sort(SUMMARY_KEYS)
        .collect()
    )


class ObservationStore:
    """A directory holding ``observations.parquet`` and the eval-only ``truth.parquet``."""

    def __init__(self, root: Path, *, summary_path: Path | None = None) -> None:
        self.root = Path(root)
        self.observations_path = self.root / "observations.parquet"
        self.truth_path = self.root / "truth.parquet"
        self.summary_path = summary_path if summary_path is not None else self.root / "observations_summary.csv"

    def write(self, observations: Sequence[ObservationRecord], truths: Sequence[TruthRecord] | None = None) -> None:
        self.write_frames(observations_frame(observations), truth_frame(truths) if truths is not None else None)

    def write_frames(self, observations: pl.DataFrame, truths: pl.DataFrame | None = None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        observations.write_parquet(self.observations_path, compression="zstd")
        if truths is not None:
            truths.write_parquet(self.truth_path, compression="zstd")
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        summarize_observations(observations.lazy()).write_csv(self.summary_path)

    def read_observations(self) -> pl.DataFrame:
        return pl.read_parquet(self.observations_path)

    def read_truth(self) -> pl.DataFrame:
        return pl.read_parquet(self.truth_path)


def reconstructed_cid(string: str, origin: str, parent_ids: Sequence[str]) -> str:
    """Candidate id rebuilt from logged provenance (QueryMeta does not carry the original cid)."""
    return stable_hex(string, origin, *parent_ids)


def load_evaluations(
    path: Path,
    split: Split = "train",
    *,
    phases: Sequence[Phase] | None = None,
    kinds: Sequence[str] = ("submit",),
    allow_test: bool = False,
) -> list[Evaluation]:
    """Answer-free ``Evaluation``s for one split, read from the observation table only.

    ``path`` is an ``observations.parquet`` file or a directory containing one. The truth
    table is never opened. Test-split loads must be requested explicitly (``allow_test``).
    """
    if split == "test" and not allow_test:
        raise ValueError("refusing to load test-split evaluations without allow_test=True")
    source = Path(path)
    if source.is_dir():
        source = source / "observations.parquet"
    frame = pl.read_parquet(source, columns=_LOADER_COLUMNS)
    frame = frame.filter(pl.col("split") == split)
    frame = frame.filter(pl.col("kind").is_in(list(kinds)))
    if phases is not None:
        frame = frame.filter(pl.col("phase").is_in(list(phases)))
    frame = frame.sort("logical_clock", maintain_order=True)
    evaluations: list[Evaluation] = []
    for row in frame.iter_rows(named=True):
        parent_ids = tuple(row["parent_ids"] or [])
        candidate = Candidate(
            string=row["input_string"],
            origin=row["origin"],
            parent_ids=parent_ids,
            cid=reconstructed_cid(row["input_string"], row["origin"], parent_ids),
        )
        evaluations.append(
            Evaluation(
                candidate=candidate,
                env_id=row["env_id"],
                question_id=row["question_id"],
                question_text=row["question_text"],
                phase=row["phase"],
                accepted=row["accepted"],
                reward=row["reward"],
            )
        )
    return evaluations
