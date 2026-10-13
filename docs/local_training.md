# Local training and recovery

Run from `C:\Projects\evs`:

```powershell
python scripts/prepare_and_train_local.py
```

Training runs for at most 50 epochs, with `patience=5`: it stops after five
consecutive epochs without improvement in validation fitness (mAP50-95 in the
installed Ultralytics version). This is a quality-based stopping rule, not a
fixed time limit; a run that keeps improving can still reach all 50 epochs.

The pLitterStreet 10-class splits contain 9,798 training, 1,960 validation,
and 1,306 test images. The downloaded ZIPs were checked against the published
MD5 values at https://zenodo.org/records/8288500 on 2026-10-13:

- `annotations.zip`: `2484e076b1e9d66036b0a15e9928692f`
- `images.zip`: `02382a3b9620ae7b086ff4c7fd11891d`

Both matched. The conversion preserves native classes: litter, pile, face_mask,
trash_bin, plastic_bag, bottle, cup, rope, sachet, straw. Local road imagery is
still needed to measure performance on the intended deployment environment.

## Checkpoints

`last.pt` saves after every completed epoch and validation. `best.pt` changes
when validation fitness matches or exceeds the best so far. `save_period=10`
controls additional numbered snapshots, not the frequency of `last.pt`.

Verified copies are published to the project root and `weights/`, using a
temporary file, flush, and atomic replacement. `last.previous.pt` and
`best.previous.pt` retain the preceding published versions. Status JSON files
record the completed epoch and whether optimizer state is available for resume.
Backups on the same disk do not protect against disk failure.

The initial run on 2026-10-13 used `scripts/watch_checkpoints.py`, polling every
two seconds. It was resumed after epoch 3 to apply `patience=5`; the resumed run
and new runs use trainer callbacks to mirror immediately after checkpoint saves.
The separate watcher is no longer needed for this run.

## Resume an interrupted run

Ensure the earlier training process has stopped, then run:

```powershell
python scripts/prepare_and_train_local.py --resume last.pt
```

This restores the checkpoint's training configuration, epoch, model and
optimizer state. Work since the last completed checkpoint must be repeated.
If the latest checkpoint is damaged, use `--resume last.previous.pt` instead.
At normal completion Ultralytics strips optimizer state from final weights;
those final weights are for inference, while the previous unstripped backup
remains available.

For the current background run, progress is recorded in
`output/training_stdout.log`, errors in `output/training_stderr.log`, and epoch
metrics in `weights/runs/full_train/results.csv`.
