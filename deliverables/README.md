# Training deliverables

These files were selected from the provided `deliverables (2).zip` archive. The archive and its model checkpoints are not included in this repository.

- `cnn_train_log.csv`: CNN training and validation log.
- `yolo_results.csv` and `yolo_results.png`: YOLO training metrics and plot.
- `yolo_confusion_matrix.png` and `yolo_confusion_matrix_normalized.png`: confusion matrices supplied with the archive.
- `inference_config.json`: configuration supplied with the archive. It is retained for reference and is **not** loaded by the current web application.

The class mapping in the archive matches the repository’s root `class_to_idx.json`. The archived checkpoint files have different SHA-256 hashes from the two checkpoint files used by the current app. The relationship between this training run, those archived files, and the deployed checkpoints has not been verified; do not present these metrics as the current app’s performance without confirming provenance and evaluating on representative data.
