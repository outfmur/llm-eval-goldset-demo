"""Shared errors. Exit code 2 is reserved for these in the CLI."""


class GoldsetError(Exception):
    """The gold file, a join, or a run artifact is not usable."""


class ScorerError(Exception):
    """A scorer could not produce a score for a case."""
