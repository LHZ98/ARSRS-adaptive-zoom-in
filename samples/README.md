# Sample Data

This folder contains a few example images and YOLO-format labels from COCO128 so you can understand the expected data layout.

- **images/**: 3 sample JPG images (`000000000009.jpg`, `000000000025.jpg`, `000000000092.jpg`).
- **labels/**: Corresponding YOLO txt labels (class_id, x_center, y_center, width, height, normalized to [0,1]).

For full pipeline runs, prepare your own dataset and place it under a `data/` directory (see main README). For medical segmentation (e.g. BUSI, brain MRI, skin), use the same folder structure as in the original project: images and masks in train/val or train/test splits.
