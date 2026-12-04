# Same-class neighbour rate (P4, Nam)

Holdout citation accuracy 0.0211 vs class prior 0.2632 (`notes/holdout.md`).

## Measurement

`same_class_rate` in `vad/train/neighbours.py` takes the train catalog and the RAFT index, drops each video's own id, and counts the share whose top hit has the same `event_class`. The class comes from the parent directory of `path` (`vad/train/holdout.py`), since the manifest has no label column.

## Result

Not measured. The plan asks for the rate on the train catalog, computed from the index rather than estimated, and forbids the test split. `cache/raft_index` is not on this machine and neither is any cache of the 1610 train videos, so the rate was not computed and no number is stated for it.

The 290-video test split was not used. A rate taken there would answer a different question from the one the plan asks, and it could not be rerun from this tree.
