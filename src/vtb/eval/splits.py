"""Leave-one-vaccine-out split generator with strict leakage checks."""

from __future__ import annotations

from collections.abc import Iterator


def leave_one_vaccine_out_splits(
    vaccine_signatures: dict[str, dict[str, float]],
) -> Iterator[tuple[str, dict[str, dict[str, float]]]]:
    """Yield ``(held_out_vaccine_id, train_signatures)`` with zero leakage."""
    for held_out in sorted(vaccine_signatures):
        train = {vid: sig for vid, sig in vaccine_signatures.items() if vid != held_out}
        assert held_out not in train
        yield held_out, train
