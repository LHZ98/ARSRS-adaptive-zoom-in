# Converted from Step2 - trainyolov8.ipynb



!nvidia-smi
     

import torch

if torch.cuda.is_available():
    dev = "cuda:0"
else:
    dev = "cpu"
device = torch.device(dev)

import os
HOME = os.getcwd()
print(HOME)

!cd ultralytics
!pip install -e ultralytics

!pip install ultralytics==8.0.0

# !pip install ultralytics==8.0.20

from IPython import display
display.clear_output()

import ultralytics

from ultralytics import YOLO

from IPython.display import display, Image

import os 
cwd = os.getcwd() 
print(cwd)

# !pip install numpy==1.23.4

# # Predict brain

!yolo task=detect \
mode=val \
# model=./weight/brain_lr/checkpoint.pth \
# model=runs/detect/train_brainlr/weights/best.pt \
model=/media/yuganlab/easystore1/projects\ collection/4adaptivesr/weight/yolodetection/brain_checkpoint.pt \
data=/media/yuganlab/easystore/projects4/data/brain_mri/foryolo_downsample2x/data.yaml \
iou=0.5 \
save=True

!yolo task=detect \
mode=predict \
model=runs/detect/train_brainlr/weights/brain_checkpoint.pt \
conf=0.5 \
source=/media/yuganlab/easystore/projects4/data/brain_mri/foryolo_downsample2x/valid/images \
save=True

# # predict skin

!yolo task=detect \
mode=val \
model=/media/yuganlab/easystore1/projects\ collection/4adaptivesr/weight/yolodetection/skin_checkpoint.pt \
data=/media/yuganlab/easystore1/projects\ collection/4adaptivesr/data/skinISBI2016/yolo_lr256/data.yaml \
iou=0.5

!yolo task=detect \
mode=predict \
model=/media/yuganlab/easystore1/projects\ collection/4adaptivesr/weight/yolodetection/skin_checkpoint.pt \
conf=0.5 \
source=/media/yuganlab/easystore1/projects\ collection/4adaptivesr/data/skinISBI2016/yolo_lr256/valid/images \
save=True \
save_crop \
hide_labels \
line_thickness = 0 \
save_txt

# #  predict BUSI

!yolo task=detect \
mode=val \
model=runs/detect/train_busilr/weights/best.pt \
data=/media/yuganlab/easystore/projects4/data/BUSI/yolo_lr256/data.yaml \
iou=0.5

!yolo task=detect \
mode=predict \
model=runs/detect/train_busilr/weights/best.pt \
conf=0.5 \
source=/media/yuganlab/easystore/projects4/data/BUSI/yolo_lr256/valid/images \
save=True \
save_crop \
hide_labels \
line_thickness = 0 \
save_txt

# # skin lesion training

from ultralytics import YOLO

!yolo task=detect \
mode=train model=yolov8m.pt \
data=/media/yuganlab/easystore1/projects\ collection/4adaptivesr/data/skinISBI2016/yolo_lr256/data.yaml \
epochs=500 \
batch=4  \
imgsz=256


# # brain mri training

from ultralytics import YOLO

!yolo task=detect \
mode=train model=yolov8m.pt \
data=/media/yuganlab/easystore/projects4/data/brain_mri/foryolo_downsample2x/data.yaml \
epochs=500 \
batch=8

# # BUSI training

from ultralytics import YOLO

!yolo task=detect \
mode=train model=yolov8m.pt \
data=/media/yuganlab/easystore/projects4/data/BUSI/yolo_lr256/data.yaml \
epochs=500 \
batch=4 \
imgsz=256

!yolo task=detect mode=train model=yolov8m.pt data=/media/yuganlab/easystore1/project3/thesis/data/data4to1/downsample4x/foryolo/data.yaml epochs=500 batch=4 lr0=0.001

!yolo task=detect \
mode=train \
model=yolov8m.pt \
data=/media/yuganlab/easystore1/project3/thesis/data/data4to1/downsample4x/foryolo/data.yaml \
epochs=500 \
batch=4 \
lr0=0.0001 \
optimizer=AdamW

!yolo task=detect \
mode=train \
model=yolov8m.pt \
data=/media/yuganlab/easystore1/project3/thesis/data/data4to1/downsample4x/foryolo/data.yaml \
epochs=500 \
batch=4 \
lr0=0.001 \
optimizer=RMSProp

#valid

!yolo task=detect \
mode=val \
model=runs/detect/train7/weights/best.pt \
data=/media/yuganlab/easystore1/project3/thesis/data/data4to1/downsample4x/foryolo/data.yaml \
iou=0.5

#Predict with a custom model
from ultralytics import YOLO

!yolo task=detect \
mode=predict \
model=runs/detect/train7/weights/best.pt \
conf=0.35 \
source=/media/yuganlab/easystore1/project3/thesis/data/data4to1/downsample4x/foryolo/valid/images \
save=True \
save_crop \
hide_labels \
line_thickness = 0 \
save_txt
