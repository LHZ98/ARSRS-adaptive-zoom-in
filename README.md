# Adaptive Region-based Super-Resolution for Segmentation (ARSRS)

Medical image analysis often requires precise segmentation. This repository implements **ARSRS**, a pipeline that combines **adaptive super-resolution** with **region-based segmentation**: it first detects regions of interest (e.g. lesions), super-resolves those regions, then runs a segmentation network on the enhanced patches. This improves both quality and efficiency compared to full-image high-resolution segmentation.

## Overview

- **Goal**: Improve medical image segmentation by applying super-resolution only where it matters (detected regions) and then segmenting at high resolution.
- **Pipeline**: Downsample → detect (YOLOv8) → crop regions → (optional pad) → super-resolve (Meta-SR) → segment (U-Net / U-Net + Transformer).
- **Datasets**: Tested on brain MRI, BUSI (ultrasound), and skin (ISBI 2016). You can adapt the code to your own data.

## Repository Structure

```
github/
├── README.md                 # This file
├── .gitignore
├── code/                     # Main pipeline code
│   ├── Step1-downsample images and masks OCT.py    # Generate LR images and labels
│   ├── Step2 - trainyolov8.py                       # Train YOLOv8 detector
│   ├── Step3 - crop the images and mask based on label.py  # Crop by detection/GT
│   ├── Step4.5-pad to square.py                    # Optional: pad crops to square
│   ├── Step5-Superresolution.py                    # Super-resolution (training/logging)
│   ├── Step6-segmentation/                         # Segmentation (U-Net, etc.)
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── unet/
│   │   └── utils/
│   ├── metasr/                 # Meta-SR super-resolution (arbitrary scale)
│   │   ├── main.py
│   │   ├── model/
│   │   ├── data/
│   │   ├── loss/
│   │   └── ...
│   ├── utils - split folders for different adap zoom in factor.py  # Prepare scale factors
│   ├── utils - eval UNet and put small region detection to full img.py
│   ├── engine.py, coco_eval.py, coco_utils.py, eval_seg_metrics.py, utils.py, transforms.py
│   └── ... (other .py scripts and helpers)
├── SSD/                       # Optional SSD-based detection code
└── samples/                   # A few sample images and YOLO labels for reference
    ├── images/
    ├── labels/
    └── README.md
```

## Requirements

- Python 3.7+
- PyTorch (with CUDA for training)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for detection (Step 2)
- For segmentation: `torch`, `wandb` (optional), and dependencies in `code/Step6-segmentation/`
- For super-resolution: see `code/metasr/README.md` (e.g. PyTorch, numpy, skimage, opencv)

Recommended: use separate conda envs for YOLOv8 (`yolo8`) and for the rest (`adapzoom` or `cyolo`) as in the original project.

## Pipeline Steps (Summary)

1. **Step 1 – Downsample**  
   Run `Step1-downsample images and masks OCT.py` to generate low-resolution images and corresponding labels/masks for experiments.

2. **Step 2 – Train YOLOv8**  
   Train an object detection model on your LR data (YOLO format). Run from terminal, e.g.:
   ```bash
   yolo task=detect mode=train model=yolov8m.pt data=path/to/your/data.yaml epochs=500 batch=4 imgsz=256
   ```
   (See also `Step2 - trainyolov8.py` for reference.)

3. **Step 3 – Crop regions**  
   Run `Step3 - crop the images and mask based on label.py` (or the brain variant) to crop images and masks according to detection results or ground-truth boxes.

4. **Step 4.5 – Pad to square (optional)**  
   If your super-resolution stage expects square inputs, run `Step4.5-pad to square.py`.

5. **Step 5 – Super-resolution**  
   Train/test Meta-SR (or other models in `metasr/`) on the cropped regions. Example:
   ```bash
   cd code/metasr
   python main.py --model metarcan --save metarcan_skin --epochs 1000 --data_train SkinCross1Train --data_test SkinCross1Test \
     --scale '1' --scale2 '2+3+4' --batch_size 16 --n_threads 1 --n_GPUs 1 --n_colors 3 \
     --data_range '1-1023/1-256' --patch_size 32
   ```

6. **Step 6 – Segmentation**  
   Train the segmentation model (U-Net or U-Net + Transformer) on high-resolution or super-resolved regions. You need to **set your data paths** in `code/Step6-segmentation/train.py` (or via a config) and then run, e.g.:
   ```bash
   cd code/Step6-segmentation
   python train.py --dir_save ./checkpoints_my_run/ --epoch 500 --amp --classes 2 --model UNet_transformer \
     --datatype brain_mri/small_region_hr --scale 128 --learning-rate 1e-5
   ```

For more segmentation examples (different datasets and settings), see the original project’s README or the docstrings in `train.py`.

## Data

- **Weights and large datasets** are not included (see `.gitignore`). Download pretrained YOLOv8 weights and place your data in a `data/` directory with the structure expected by each step.
- **samples/** contains a few COCO128 images and YOLO labels only to illustrate the expected format.

## Citation

If you use this code, please cite the paper associated with the Adaptive Zoom-in / ARSRS method (see the PDF in the original project repository).

## License

See the original project and dependencies (YOLOv8, Meta-SR, etc.) for their respective licenses.
