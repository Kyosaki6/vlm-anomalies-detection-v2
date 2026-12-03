# Same-class neighbour rate (P4, Nam)

Holdout citation accuracy 0.0211 vs class prior 0.2632 (`notes/holdout.md`).

## Measurement

`same_class_rate` in `vad/train/neighbours.py` takes the train catalog and the RAFT index, drops each video's own id, and counts the share whose top hit has the same `event_class`.

## Result

The train index is not on this machine. `cache/raft_index` does not exist, and no cache of the 1610 train videos is present, so the train rate is not measured and was not estimated.

The only complete index available is the 290-video test split, from `cache_embeddings_all` joined to `manifests/ucf_test.csv`. On that index the function returns 181/290, which is 0.6241. This is the test split, not the train catalog the plan names, so it does not answer whether the train index returns same-class neighbours.

Worst class: Abuse, at 0/2. Assault, Robbery, Stealing and Vandalism are also 0, so Abuse is not uniquely worst.
