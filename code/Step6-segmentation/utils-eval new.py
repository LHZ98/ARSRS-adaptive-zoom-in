# Converted from utils-eval new.ipynb

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.autograd import Variable
import os,sys
import scipy.io as scio 
import matplotlib.pyplot as plt
import math
import pprint
import cv2
import scipy.ndimage as ndimage
import time
from PIL import Image, ImageOps
import glob
%matplotlib inline
plt.rcParams['figure.figsize'] = (10.0, 8.0) # set default size of plots
plt.rcParams['image.interpolation'] = 'nearest'
plt.rcParams['image.cmap'] = 'gray'

%load_ext autoreload
%autoreload 2

# os.environ["CUDA_VISIBLE_DEVICES"] = "2"
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

from pathlib import Path
pathhere = os.getcwd()
two_up = Path(pathhere).resolve().parents[1]

# # brain lr region

sr_test=0
sr_pad = 0
channel = 3
propose=0
PATH = str(two_up) + '/weight/brain_lr_region' + '/checkpoint.pth' 
# brain mri lr region
size = 64  #image scale or image size
in_files = sorted(glob.glob('../data/brain_mri/small_region_downsample2x/images/test/*.jpg'))
gt_files = sorted(glob.glob('../data/brain_mri/small_region_downsample2x/labels/test/*.png'))
out_path = '../data_seg_res/brain_lr_small_region/'
# #brain lr smallregion 128 
label_path =  "../data/brain_mri/foryolo_downsample2x/valid/labels"
images_path = "../data/brain_mri/downsample2x/images/test"
masks_path = "../data/brain_mri/downsample2x/labels/test"
pred_mask_path = '../data_seg_res/brain_lr_small_region/'
out_path_mask = '../data_seg_res/brain_lr_region_to_img/'
#brain lr smallregion 128 to img
f=256
hr_data=0
images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
preds_path = '../data_seg_res/brain_lr_region_to_img/'

# # brain hr region

sr_test=0
sr_pad = 0
channel = 3
propose = 0
PATH = os.getcwd() + '/checkpoints_brain_hr_region' + '/checkpoint.pth' 
# brain mri hr region
size = 128  #image scale or image size
in_files = sorted(glob.glob('../data/brain_mri/small_region_hr/images/test/*.jpg'))
gt_files = sorted(glob.glob('../data/brain_mri/small_region_hr/labels/test/*.png'))
out_path = '../data_seg_res/brain_hr_small_region/'
# # #brain hr smallregion 128 
label_path =  "../data/brain_mri/foryolo_downsample2x/valid/labels"
images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
pred_mask_path = '../data_seg_res/brain_hr_small_region/'
out_path_mask = '../data_seg_res/brain_hr_region_to_img/'
#brain hr smallregion 128 to img
f=256
hr_data=1
images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
preds_path = '../data_seg_res/brain_hr_region_to_img/'

# # brain yolo res lr region

sr_test=0
sr_pad = 0
channel = 3
propose = 0
PATH = os.getcwd() + '/checkpoints_brain_lr_region' + '/checkpoint.pth' 
# brain lr region yolores
size = 64  #image scale or image size
in_files = sorted(glob.glob('../data/brain_mri/brain_yolo_res/images/test/*.png'))
gt_files = sorted(glob.glob('../data/brain_mri/brain_yolo_res/labels/test/*.png'))
out_path = '../data_seg_res/yolo_res_brain_lr_region/'
#####################yolo res
#brain lr smallregion 128 yolo res
label_path = '../runs/detect/predict_brain/labels'
images_path = "../data/brain_mri/downsample2x/images/test"
masks_path = "../data/brain_mri/downsample2x/labels/test"
pred_mask_path = '../data_seg_res/yolo_res_brain_lr_region/'
out_path_mask = '../data_seg_res/yolo_res_brain_lr_region_to_img/'
#skin lr smallregion 128 yolo res to img
f=256
hr_data=0
images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
preds_path = '../data_seg_res/yolo_res_brain_lr_region_to_img/'

# # brain yolo res hr region

sr_test=0
sr_pad = 0
propose=0
channel = 3
PATH = os.getcwd() + '/checkpoints_brain_hr_region' + '/checkpoint.pth' 
# brain lr region yolores
size = 128  #image scale or image size
in_files = sorted(glob.glob('../data/brain_mri/brain_yolo_res_hr/images/test/*.png'))
gt_files = sorted(glob.glob('../data/brain_mri/brain_yolo_res_hr/labels/test/*.png'))
out_path = '../data_seg_res/yolo_res_brain_hr_region/'
#####################yolo res
#brain lr smallregion 128 yolo res
label_path = '../runs/detect/predict_brain/labels'
images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
pred_mask_path = '../data_seg_res/yolo_res_brain_hr_region/'
out_path_mask = '../data_seg_res/yolo_res_brain_hr_region_to_img/'
#skin lr smallregion 128 yolo res to img
f=256
hr_data=1
images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
preds_path = '../data_seg_res/yolo_res_brain_hr_region_to_img/'

# # brain yolo res sr from lr region

channel = 3
sr_test=1
sr_pad = 0
propose = 0
PATH = os.getcwd() + '/checkpoints_brain_hr_region' + '/checkpoint.pth' 
# brain lr region yolores
size = 128  #image scale or image size
in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_brain_test/results/*.png'))
in_files_2 = '../metasr/BrainYoloRes/HR/'
out_path = '../data_seg_res/yolo_res_brain_lr_region_sr/'
#brain lr smallregion 128 yolo res
label_path = '../runs/detect/predict_brain/labels'
images_path = "../data/brain_mri/downsample2x/images/test"
masks_path = "../data/brain_mri/downsample2x/labels/test"
pred_mask_path_sr = '../data_seg_res/yolo_res_brain_lr_region_sr/'
pred_mask_path = '../data_seg_res/yolo_res_brain_hr_region/'
out_path_mask = '../data_seg_res/yolo_res_brain_lr_region_sr_to_img/'
#brain lr smallregion 128 yolo res to img
f=256
images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
preds_path = '../data_seg_res/yolo_res_brain_lr_region_sr_to_img/'

# # brain yolo res sr from lr region proposed

channel = 3
sr_test=1
sr_pad = 0
propose=1
# PATH = '../LC/models/model_brain/seg_module.model' 
PATH = str(two_up) + '/weight/brain_hr_region_proposed' + '/checkpoint.pth' 

# brain lr region yolores
size = 128  #image scale or image size
in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_brain_test/results/*.png'))
in_files_2 = '../metasr/BrainYoloRes/HR/'
out_path = str(two_up)+'/results/yolo_res_brain_lr_region_sr_ours/'
#brain lr smallregion 128 yolo res
label_path = '../runs/detect/predict_brain/labels'
images_path = str(two_up)+"/data/brain_mri/downsample2x/images/test"
masks_path = str(two_up)+"/data/brain_mri/downsample2x/labels/test"
pred_mask_path_sr = str(two_up)+'/results/yolo_res_brain_lr_region_sr_ours/'
pred_mask_path = str(two_up)+'/results/yolo_res_brain_hr_region/'
out_path_mask = str(two_up)+'/results/yolo_res_brain_lr_region_sr_to_img_ours/'
#brain lr smallregion 128 yolo res to img
f=256
images_path = str(two_up)+"/data/brain_mri/hr/images/test"
masks_path = str(two_up)+"/data/brain_mri/hr/labels/test"
preds_path = str(two_up)+'/results/yolo_res_brain_lr_region_sr_to_img_ours/'

# # skin lr region

sr_test=0
sr_pad = 0
channel = 3
propose=0
PATH = os.getcwd() + '/checkpoints_skin_lr_region' + '/checkpoint.pth' 
# skin lr region
size = 128  #image scale or image size
in_files = sorted(glob.glob('../data/skinISBI2016/small_region_lr256/images/test/*.jpg'))
gt_files = sorted(glob.glob('../data/skinISBI2016/small_region_lr256/labels/test/*.png'))
out_path = '../data_seg_res/skin_lr_region/'
# #skin lr smallregion 128
label_path = "../data/skinISBI2016/yolo_lr256/valid/labels"
images_path = "../data/skinISBI2016/lr_resize256/images/test"
masks_path = "../data/skinISBI2016/lr_resize256/labels/test"
pred_mask_path = '../data_seg_res/skin_lr_region/'
out_path_mask = '../data_seg_res/skin_lr_region_to_img/'
# skin lr smallregion 128 to img
f=256
hr_data=0
images_path = "../data/skinISBI2016/lr_resize256/images/test"
masks_path = "../data/skinISBI2016/lr_resize256/labels/test"
preds_path = '../data_seg_res/skin_lr_region_to_img/'

# # skin hr region

sr_test=0
sr_pad = 0
channel = 3
PATH = os.getcwd() + '/checkpoints_skin_hr_region' + '/checkpoint.pth' 
# skin hr region
size = 256  #image scale or image size
in_files = sorted(glob.glob('../data/skinISBI2016/small_region_hr1024/images/test/*.jpg'))
gt_files = sorted(glob.glob('../data/skinISBI2016/small_region_hr1024/labels/test/*.png'))
out_path = '../data_seg_res/skin_hr_region/'
# #skin hr smallregion 256
label_path = "../data/skinISBI2016/yolo_lr256/valid/labels"
images_path = "../data/skinISBI2016/hr_resize1024/images/test"
masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
pred_mask_path = '../data_seg_res/skin_hr_region/'
out_path_mask = '../data_seg_res/skin_hr_region_to_img/'
#skin hr smallregion 256 to img
f=256
images_path = "../data/skinISBI2016/hr_resize1024/images/test"
masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
preds_path = '../data_seg_res/skin_hr_region_to_img/'

# # skin yolo res lr region

sr_test=0
sr_pad = 0
channel = 3
propose=0
PATH = os.getcwd() + '/checkpoints_skin_lr_region' + '/checkpoint.pth' 
# skin lr region yolores
size = 128  #image scale or image size
in_files = sorted(glob.glob('../data/skinISBI2016/skin_yolo_res/images/test/*.png'))
gt_files = sorted(glob.glob('../data/skinISBI2016/skin_yolo_res/labels/test/*.png'))
out_path = '../data_seg_res/yolo_res_skin_lr_region/'

# #skin lr smallregion 128 yolo res
label_path = '../runs/detect/predict_skin/labels'
images_path = "../data/skinISBI2016/lr_resize256/images/test"
masks_path = "../data/skinISBI2016/lr_resize256/labels/test"
pred_mask_path = '../data_seg_res/yolo_res_skin_lr_region/'
out_path_mask = '../data_seg_res/yolo_res_skin_lr_region_to_img/'

# #skin lr smallregion 128 yolo res to img
f=1024
hr_data=0
images_path = "../data/skinISBI2016/hr_resize1024/images/test"
masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
preds_path = '../data_seg_res/yolo_res_skin_lr_region_to_img/'

# # skin yolo res hr region

sr_test=0
sr_pad = 0
hr_data=0
channel = 3
PATH = os.getcwd() + '/checkpoints_skin_hr_region' + '/checkpoint.pth' 
# skin lr region yolores
size = 256  #image scale or image size
in_files = sorted(glob.glob('../data/skinISBI2016/skin_yolo_res_hr/images/test/*.png'))
gt_files = sorted(glob.glob('../data/skinISBI2016/skin_yolo_res_hr/labels/test/*.png'))
out_path = '../data_seg_res/yolo_res_skin_hr_region/'

# #skin lr smallregion 128 yolo res
label_path = '../runs/detect/predict_skin/labels'
images_path = "../data/skinISBI2016/hr_resize1024/images/test"
masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
pred_mask_path = '../data_seg_res/yolo_res_skin_hr_region/'
out_path_mask = '../data_seg_res/yolo_res_skin_hr_region_to_img/'

# #skin lr smallregion 128 yolo res to img
f=1024
hr_data=1
images_path = "../data/skinISBI2016/hr_resize1024/images/test"
masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
preds_path = '../data_seg_res/yolo_res_skin_hr_region_to_img/'

# # skin  yolo res sr from lr region

channel = 3
sr_test=1
sr_pad = 0
propose = 0
PATH = os.getcwd() + '/checkpoints_skin_hr_region' + '/checkpoint.pth' 
# brain lr region yolores
size = 256  #image scale or image size
in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_skin_test/results/*.png'))
in_files_2 = '../metasr/SkinYoloRes/HR/'
out_path = '../data_seg_res/yolo_res_skin_lr_region_sr/'
#brain lr smallregion 128 yolo res
label_path = '../runs/detect/predict_skin/labels'
images_path = "../data/skinISBI2016/hr_resize1024/images/test"
masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
pred_mask_path_sr = '../data_seg_res/yolo_res_skin_lr_region_sr/'
pred_mask_path = '../data_seg_res/yolo_res_skin_hr_region/'
out_path_mask = '../data_seg_res/yolo_res_skin_lr_region_sr_to_img/'
#brain lr smallregion 128 yolo res to img
f=1024
hr_data=1
images_path = "../data/skinISBI2016/hr_resize1024/images/test"
masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
preds_path = '../data_seg_res/yolo_res_skin_lr_region_sr_to_img/'

# # skin  yolo res sr from lr region Proposed

channel = 3
sr_test=1
sr_pad = 0
propose=1
# PATH = os.getcwd() + '/checkpoints_skin_hr_region_proposed' + '/checkpoint.pth' 
PATH = "/media/yuganlab/easystore1/projects collection/4adaptivesr/weight/skin_hr_region_proposed/checkpoint.pth"

print(os.getcwd())
# brain lr region yolores
size = 256  #image scale or image size
in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_skin_test/results/*.png'))
in_files_2 = str(two_up)+'/metasr/SkinYoloRes/HR/'
out_path = str(two_up)+'/results/yolo_res_skin_lr_region_sr_ours/'
#brain lr smallregion 128 yolo res
label_path = str(two_up)+'/runs/detect/predict_skin/labels'
images_path = str(two_up)+'/data/skinISBI2016/hr_resize1024/images/test'
masks_path = str(two_up)+'/data/skinISBI2016/hr_resize1024/labels/test'
pred_mask_path_sr = str(two_up)+'/results/yolo_res_skin_lr_region_sr_ours/'
pred_mask_path = str(two_up)+'/results/yolo_res_skin_hr_region/'
out_path_mask = str(two_up)+'/results/yolo_res_skin_lr_region_sr_to_img_ours/'
#brain lr smallregion 128 yolo res to img
f=1024
hr_data=1
images_path = str(two_up)+'/data/skinISBI2016/hr_resize1024/images/test'
masks_path = str(two_up)+'/data/skinISBI2016/hr_resize1024/labels/test'
preds_path = str(two_up)+'/results/yolo_res_skin_lr_region_sr_to_ours/'

# # busi lr region

sr_test=0
sr_pad = 0
channel = 1
propose=0
PATH = os.getcwd() + '/checkpoints_busi_lr_region' + '/checkpoint.pth' 
# busi lr region
size = 128  #image scale or image size
in_files = sorted(glob.glob('../data/BUSI/small_region_lr256/images/test/*.png'))
gt_files = sorted(glob.glob('../data/BUSI/small_region_lr256/labels/test/*.png'))
out_path = '../data_seg_res/busi_lr_region/'
# #BUSI lr smallregion 128 
label_path = "../data/BUSI/yolo_lr256/valid/labels"
images_path = "../data/BUSI/lr_resize256/images/test"
masks_path = "../data/BUSI/lr_resize256/labels/test"
pred_mask_path = '../data_seg_res/busi_lr_region/'
out_path_mask = '../data_seg_res/busi_lr_region_to_img/'
#busi lr smallregion 128 to img
f=512
hr_data=0
images_path = "../data/BUSI/lr_resize256/images/test"
masks_path = "../data/BUSI/lr_resize256/labels/test"
preds_path = '../data_seg_res/busi_lr_region_to_img/'

# # busi hr region

sr_test=0
sr_pad = 0
channel = 1
PATH = os.getcwd() + '/checkpoints_busi_hr_region' + '/checkpoint.pth' 

# busi hr region
size = 256  #image scale or image size
in_files = sorted(glob.glob('../data/BUSI/small_region_hr512/images/test/*.png'))
gt_files = sorted(glob.glob('../data/BUSI/small_region_hr512/labels/test/*.png'))
out_path = '../data_seg_res/busi_hr_region/'
# #BUSI hr smallregion 256 
label_path = "../data/BUSI/yolo_lr256/valid/labels"
images_path = "../data/BUSI/hr_resize512/images/test"
masks_path = "../data/BUSI/hr_resize512/labels/test"
pred_mask_path = '../data_seg_res/busi_hr_region/'
out_path_mask = '../data_seg_res/busi_hr_region_to_img/'
#busi hr smallregion 256 to img
f=512
hr_data=1
images_path = "../data/BUSI/hr_resize512/images/test"
masks_path = "../data/BUSI/hr_resize512/labels/test"
preds_path = '../data_seg_res/busi_hr_region_to_img/'

# # busi yolo res lr region

sr_test=0
sr_pad = 0
channel = 1
propose = 0

PATH = os.getcwd() + '/checkpoints_busi_lr_region' + '/checkpoint.pth' 
# busi lr region yolores
size = 128  #image scale or image size
in_files = sorted(glob.glob('../data/BUSI/busi_yolo_res/images/test/*.png'))
gt_files = sorted(glob.glob('../data/BUSI/busi_yolo_res/labels/test/*.png'))
out_path = '../data_seg_res/yolo_res_busi_lr_region/'
# #BUSI lr smallregion 128 yolo res
label_path = '../runs/detect/predict_busi/labels'
images_path = "../data/BUSI/lr_resize256/images/test"
masks_path = "../data/BUSI/lr_resize256/labels/test"
pred_mask_path = '../data_seg_res/yolo_res_busi_lr_region/'
out_path_mask = '../data_seg_res/yolo_res_busi_lr_region_to_img/'
#busi lr smallregion 128 yolo res to img
f=512
hr_data=0
images_path = "../data/BUSI/hr_resize512/images/test"
masks_path = "../data/BUSI/hr_resize512/labels/test"
preds_path = '../data_seg_res/yolo_res_busi_lr_region_to_img/'

# # busi yolo res hr region

sr_test=0
sr_pad = 0
hr_data=1
propose = 0
channel = 1
PATH = os.getcwd() + '/checkpoints_busi_hr_region' + '/checkpoint.pth' 
# busi hr region yolores
size = 256  #image scale or image size
in_files = sorted(glob.glob('../data/BUSI/busi_yolo_res_hr/images/test/*.png'))
gt_files = sorted(glob.glob('../data/BUSI/busi_yolo_res_hr/labels/test/*.png'))
out_path = '../data_seg_res/yolo_res_busi_hr_region/'
# #BUSI hr smallregion 128 yolo res
label_path = '../runs/detect/predict_busi/labels'
images_path = "../data/BUSI/hr_resize512/images/test"
masks_path = "../data/BUSI/hr_resize512/labels/test"
pred_mask_path = '../data_seg_res/yolo_res_busi_hr_region/'
out_path_mask = '../data_seg_res/yolo_res_busi_hr_region_to_img/'
#busi hr smallregion 128 yolo res to img
f=512
hr_data=1
images_path = "../data/BUSI/hr_resize512/images/test"
masks_path = "../data/BUSI/hr_resize512/labels/test"
preds_path = '../data_seg_res/yolo_res_busi_hr_region_to_img/'

# # busi  yolo res sr from lr region

channel = 1
sr_test=1
sr_pad = 0
propose = 0

PATH = os.getcwd() + '/checkpoints_busi_hr_region' + '/checkpoint.pth' 
# brain lr region yolores
size = 256  #image scale or image size
in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_busi_test/results/*.png'))
in_files_2 = '../metasr/BUSIYoloRes/HR/'
out_path = '../data_seg_res/yolo_res_busi_lr_region_sr/'
#brain lr smallregion 128 yolo res
label_path = '../runs/detect/predict_busi/labels'
images_path = "../data/BUSI/lr_resize256/images/test"
masks_path = "../data/BUSI/lr_resize256/labels/test"
pred_mask_path_sr = '../data_seg_res/yolo_res_busi_lr_region_sr/'
pred_mask_path = '../data_seg_res/yolo_res_busi_hr_region/'
out_path_mask = '../data_seg_res/yolo_res_busi_lr_region_sr_to_img/'
#brain lr smallregion 128 yolo res to img
f=512
hr_data=1
images_path = "../data/BUSI/hr_resize512/images/test"
masks_path = "../data/BUSI/hr_resize512/labels/test"
preds_path = '../data_seg_res/yolo_res_busi_lr_region_sr_to_img/'

# # busi yolo res sr from lr region proposed

channel = 1
sr_test=1
sr_pad = 0
propose=1
PATH = os.getcwd() + '/checkpoints_busi_hr_region_proposed' + '/checkpoint.pth' 
# brain lr region yolores
size = 256  #image scale or image size
in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_busi_test/results/*.png'))
in_files_2 = '../metasr/BUSIYoloRes/HR/'
out_path = '../data_seg_res/yolo_res_busi_lr_region_sr_ours/'
#brain lr smallregion 128 yolo res
label_path = '../runs/detect/predict_busi/labels'
images_path = "../data/BUSI/lr_resize256/images/test"
masks_path = "../data/BUSI/lr_resize256/labels/test"
pred_mask_path_sr = '../data_seg_res/yolo_res_busi_lr_region_sr_ours/'
pred_mask_path = '../data_seg_res/yolo_res_busi_hr_region/'
out_path_mask = '../data_seg_res/yolo_res_busi_lr_region_sr_to_img_ours/'
#brain lr smallregion 128 yolo res to img
f=512
hr_data=1
images_path = "../data/BUSI/hr_resize512/images/test"
masks_path = "../data/BUSI/hr_resize512/labels/test"
preds_path = '../data_seg_res/yolo_res_busi_lr_region_sr_to_ours/'

from unet import UNet,Unet_cross_scale_transformer,Unet_cross_scale_transformer_nospatial,Unet_cross_scale_transformer_noself
# channel = 3

if not propose:
    model = UNet(n_channels=channel, n_classes=2)
else:
    model = Unet_cross_scale_transformer(n_channels=channel, n_classes=2)



model.load_state_dict(torch.load(PATH, map_location=device))
model.to(device=device)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
total_params

import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from utils.data_loading import BasicDataset
from utils.data_loading_1channel import BasicDataset as BasicDataset1channel
import glob 
import pathlib

from unet import UNet
# from utils.utils import plot_img_and_mask

def predict_img(net,
                full_img,
                device,
                scale_factor,
                out_threshold=0.5):
    net.eval()

    img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))

    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        tic = time.time()
        output = net(img).cpu()
        if net.n_classes > 1:
            mask = output.argmax(dim=1)
#             print(np.unique(mask))
        else:
            mask = torch.sigmoid(output) > out_threshold
        toc = time.time()
        print(toc-tic)
    return mask[0].long().squeeze().numpy()

if sr_test==0:
    p = pathlib.Path(out_path)
    p.mkdir(parents=True, exist_ok=True)

    for i in range(len(in_files)):

        filename = in_files[i]
        gt_filename = gt_files[i]
    #     compare = tocompare[i]
    #     compareimg = Image.open(compare)
        img = Image.open(filename)
    #     print(img.size)
        mask = predict_img(net=model,
                           full_img=img,
                           scale_factor=size,
                           out_threshold=0.5,
                           device=device)
        mask = mask.astype(np.uint8)
        mask = cv2.resize(mask,(img.size[0],img.size[1]),interpolation = cv2.INTER_CUBIC)



        gt = cv2.imread(gt_filename)

        if 'BUSI' not in filename:
            mask = np.repeat(mask[..., np.newaxis], 3, axis=2)
        else:
            gt = gt[:,:,0]

    #     re = np.concatenate((img,mask*255,gt),1)

    #     plt.imshow(re)
    #     plt.show()

    #     print(np.unique(mask))


        save_path = out_path + os.path.basename(filename)[:-4]+'.png'
        print(save_path)
        cv2.imwrite(save_path, mask*255)
        
    all_label_files = sorted(os.listdir(label_path))  
    all_images = sorted(os.listdir(images_path))  
    all_masks = sorted(os.listdir(masks_path))  
    all_preds = sorted(os.listdir(pred_mask_path))  

    p = pathlib.Path(out_path_mask)
    p.mkdir(parents=True, exist_ok=True)

    for ind,txtfile_name in enumerate(all_label_files):
        file_path = label_path+'/'+txtfile_name
        file1 = open(file_path, 'r')
        Lines = file1.readlines()

        print(txtfile_name)
        if 'skin' in file_path:
            img_name = txtfile_name[:-4]+'.jpg'
            mask_name = txtfile_name[:-4]+'_Segmentation.png'
        elif 'busi' in file_path or 'BUSI' in file_path:
            img_name = txtfile_name[:-4]+'.png'
            mask_name = txtfile_name[:-4]+'_mask.png'
        elif 'brain' in file_path:
            img_name = txtfile_name[:-4]+'.jpg'
            mask_name = txtfile_name[:-4]+'_mask.png'
        print(img_name)
        print(mask_name)


        img_path = images_path + '/' + img_name
        mask_path = masks_path + '/' + mask_name
        img_basename = os.path.basename(img_path)

        image = Image.open(img_path)
        m,n = image.size
        mask = Image.open(mask_path).convert('L')

        pred_out = np.zeros((m,n))

        cnt=0
        for line in Lines:
            cnt=cnt+1
            pred_name = txtfile_name[:-4]+'_'+str(cnt)+'.png'
            pred_path = pred_mask_path + '/' + pred_name
            pred = Image.open(pred_path).convert('L')

            words = line.split()
            x = float(words[1])
            y = float(words[2])
            w = float(words[3])
            h = float(words[4])

            xmax = round((2*m*x+m*w)/2)
            xmin = round(2*m*x-xmax)
            ymax = round((2*n*y+n*h)/2)
            ymin = round(2*n*y-ymax)

            pred = np.asarray(pred)
            if hr_data:
                pred_copy = pred[6:-6,6:-6]
            else:
                pred_copy = pred[3:-3,3:-3]
            pred_copy = cv2.resize(pred_copy,(xmax-xmin,ymax-ymin))
            pred_out[ymin:ymax,xmin:xmax] = pred_copy

        pred_save_name = out_path_mask+'/'+img_basename[:-4]+'.png'
        cv2.imwrite(pred_save_name,pred_out)

        toshow = np.concatenate((np.asarray(mask),pred_out),1)
        plt.imshow(toshow)
        plt.show()

# # yolo res sr test

if sr_test and not sr_pad:
    p = pathlib.Path(out_path)
    p.mkdir(parents=True, exist_ok=True)

    for i in range(len(in_files)):
        filename = in_files[i]
    #     print(filename)

        path_file_out = filename.split("_noisex")[0]
        path_file_out = os.path.basename(path_file_out)+'.png'

        path_sr_pre = filename.split("srx")[1]
        path_sr = path_sr_pre.split("_")[0]

        if float(path_sr)>1:
            print(filename)
            img = Image.open(filename)
            mask = predict_img(net=model,
                               full_img=img,
                               scale_factor=size,
                               out_threshold=0.5,
                               device=device)
            mask = mask.astype(np.uint8)
            mask = cv2.resize(mask,(img.size[0],img.size[1]),interpolation = cv2.INTER_CUBIC)

            save_path = out_path + path_file_out


        else:
            path = os.path.join(in_files_2+ path_file_out)
            print(path)
            img = Image.open(path)
            if 'BUSI' in path:
                img = ImageOps.grayscale(img) 
            mask = predict_img(net=model,
                               full_img=img,
                               scale_factor=size,
                               out_threshold=0.5,
                               device=device)
            mask = mask.astype(np.uint8)
            mask = cv2.resize(mask,(img.size[0],img.size[1]),interpolation = cv2.INTER_CUBIC)

            save_path = out_path + path_file_out

        if 'busi' not in filename:
            mask = np.repeat(mask[..., np.newaxis], 3, axis=2)
    #     else:
    #         mask = np.squeeze(mask[:,:,0])

    #     re = np.concatenate((img,mask*255),1)

    #     plt.imshow(re)
    #     plt.show()

    #     print(np.unique(mask))
        print(save_path)

        cv2.imwrite(save_path, mask*255)
    
    
    
    all_label_files = sorted(os.listdir(label_path))  
    all_images = sorted(os.listdir(images_path))  
    all_masks = sorted(os.listdir(masks_path))  
    all_preds = sorted(os.listdir(pred_mask_path))  

    p = pathlib.Path(out_path_mask)
    p.mkdir(parents=True, exist_ok=True)

    for ind,txtfile_name in enumerate(all_label_files):
        file_path = label_path+'/'+txtfile_name
        file1 = open(file_path, 'r')
        Lines = file1.readlines()

        print(txtfile_name)
        if 'skin' in file_path:
            img_name = txtfile_name[:-4]+'.jpg'
            mask_name = txtfile_name[:-4]+'_Segmentation.png'
        elif 'busi' in file_path or 'BUSI' in file_path:
            img_name = txtfile_name[:-4]+'.png'
            mask_name = txtfile_name[:-4]+'_mask.png'
        elif 'brain' in file_path:
            img_name = txtfile_name[:-4]+'.jpg'
            mask_name = txtfile_name[:-4]+'_mask.png'
        print(img_name)
        print(mask_name)


        img_path = images_path + '/' + img_name
        mask_path = masks_path + '/' + mask_name
        img_basename = os.path.basename(img_path)

        image = Image.open(img_path)
        m,n = image.size
        mask = Image.open(mask_path).convert('L')

        pred_out = np.zeros((m,n))

        cnt=0
        for line in Lines:
            cnt=cnt+1
            pred_name = txtfile_name[:-4]+'_'+str(cnt)+'.png'
            pred_path = pred_mask_path + '/' + pred_name
            pred_path_sr =  pred_mask_path_sr + '/' + pred_name
            pred = Image.open(pred_path).convert('L')
            pred_sr = Image.open(pred_path_sr).convert('L')

            width, height = pred.size 
            pred_sr = pred_sr.resize((width,height))

            words = line.split()
            x = float(words[1])
            y = float(words[2])
            w = float(words[3])
            h = float(words[4])

            xmax = round((2*m*x+m*w)/2)
            xmin = round(2*m*x-xmax)
            ymax = round((2*n*y+n*h)/2)
            ymin = round(2*n*y-ymax)

            pred = np.asarray(pred_sr)
            pred_copy = pred[6:-6,6:-6]
            pred_copy = cv2.resize(pred_copy,(xmax-xmin,ymax-ymin))
            pred_out[ymin:ymax,xmin:xmax] = pred_copy

        pred_save_name = out_path_mask+'/'+img_basename[:-4]+'.png'
        cv2.imwrite(pred_save_name,pred_out)
        print(pred_save_name)
#         toshow = np.concatenate((np.asarray(mask),pred_out),1)
#         plt.imshow(toshow)
#         plt.show()

# # yolo res sr test sr pad

if sr_test and sr_pad:
    p = pathlib.Path(out_path)
    p.mkdir(parents=True, exist_ok=True)

    for i in range(len(in_files)):
        filename = in_files[i]
    #     print(filename)

        path_file_out = filename.split("_noisex")[0]
        path_file_out = os.path.basename(path_file_out)+'.png'

        path_sr_pre = filename.split("srx")[1]
        path_sr = path_sr_pre.split("_")[0]

        if float(path_sr)>1:
            print(filename)
            img = Image.open(filename)
            mask = predict_img(net=model,
                               full_img=img,
                               scale_factor=size,
                               out_threshold=0.5,
                               device=device)
            mask = mask.astype(np.uint8)
            mask = cv2.resize(mask,(img.size[0],img.size[1]),interpolation = cv2.INTER_CUBIC)

            save_path = out_path + path_file_out


        else:
            path = os.path.join(in_files_2+ path_file_out)
            print(path)
            img = Image.open(path)
            if 'BUSI' in path:
                img = ImageOps.grayscale(img) 
            mask = predict_img(net=model,
                               full_img=img,
                               scale_factor=size,
                               out_threshold=0.5,
                               device=device)
            mask = mask.astype(np.uint8)
            mask = cv2.resize(mask,(img.size[0],img.size[1]),interpolation = cv2.INTER_CUBIC)

            save_path = out_path + path_file_out

        if 'busi' not in filename:
            mask = np.repeat(mask[..., np.newaxis], 3, axis=2)
    #     else:
    #         mask = np.squeeze(mask[:,:,0])

    #     re = np.concatenate((img,mask*255),1)

    #     plt.imshow(re)
    #     plt.show()

    #     print(np.unique(mask))
        print(save_path)

        cv2.imwrite(save_path, mask*255)
    
    
    
    all_label_files = sorted(os.listdir(label_path))  
    all_images = sorted(os.listdir(images_path))  
    all_masks = sorted(os.listdir(masks_path))  
    all_preds = sorted(os.listdir(pred_mask_path))  

    p = pathlib.Path(out_path_mask)
    p.mkdir(parents=True, exist_ok=True)

    for ind,txtfile_name in enumerate(all_label_files):
        file_path = label_path+'/'+txtfile_name
        file1 = open(file_path, 'r')
        Lines = file1.readlines()

        print(txtfile_name)
        if 'skin' in file_path:
            img_name = txtfile_name[:-4]+'.jpg'
            mask_name = txtfile_name[:-4]+'_Segmentation.png'
        elif 'busi' in file_path or 'BUSI' in file_path:
            img_name = txtfile_name[:-4]+'.png'
            mask_name = txtfile_name[:-4]+'_mask.png'
        elif 'brain' in file_path:
            img_name = txtfile_name[:-4]+'.jpg'
            mask_name = txtfile_name[:-4]+'_mask.png'
        print(img_name)
        print(mask_name)


        img_path = images_path + '/' + img_name
        mask_path = masks_path + '/' + mask_name
        img_basename = os.path.basename(img_path)

        image = Image.open(img_path)
        m,n = image.size
        mask = Image.open(mask_path).convert('L')

        pred_out = np.zeros((m,n))

        cnt=0
        for line in Lines:
            cnt=cnt+1
            pred_name = txtfile_name[:-4]+'_'+str(cnt)+'.png'
            pred_path = pred_mask_path + '/' + pred_name
            pred_path_sr =  pred_mask_path_sr + '/' + pred_name
            pred = Image.open(pred_path).convert('L')
            pred_sr = Image.open(pred_path_sr).convert('L')

            width, height = pred.size 
            sizetobe = np.max((width,height))
            pred_sr = pred_sr.resize((sizetobe,sizetobe))
            
            pred_sr = np.asarray(pred_sr)

            if width<sizetobe:
                pred_sr = pred_sr[int((sizetobe-width)//2):int((sizetobe-width)//2),:]
            else:
                pred_sr = pred_sr[:,int((sizetobe-height)//2):int((sizetobe-height)//2)]
                
            pred_sr = np.resize(pred_sr,(width,height))
            
            words = line.split()
            x = float(words[1])
            y = float(words[2])
            w = float(words[3])
            h = float(words[4])

            xmax = round((2*m*x+m*w)/2)
            xmin = round(2*m*x-xmax)
            ymax = round((2*n*y+n*h)/2)
            ymin = round(2*n*y-ymax)

            pred = np.asarray(pred_sr)
            pred_copy = pred[6:-6,6:-6]
            pred_copy = cv2.resize(pred_copy,(xmax-xmin,ymax-ymin))
            pred_out[ymin:ymax,xmin:xmax] = pred_copy

        pred_save_name = out_path_mask+'/'+img_basename[:-4]+'.png'
        cv2.imwrite(pred_save_name,pred_out)
        print(pred_save_name)
#         toshow = np.concatenate((np.asarray(mask),pred_out),1)
#         plt.imshow(toshow)
#         plt.show()

# # get metrics

dice_score = []
pa_score = []
IoU_score=[]
sens_score = []
spec_score = []
ahd_score = []
kappa_score=[]

def iou_score(gt,pred):
    """
    Compute Intersection over Union (IoU) score between ground truth and predicted segmentation masks.
    
    Parameters:
    - gt: numpy array of the ground truth segmentation mask.
    - pred: numpy array of the predicted segmentation mask.
    
    Returns:
    - iou: The IoU score as a float.
    """
    intersection = np.logical_and(gt, pred)
    union = np.logical_or(gt, pred)
    iou = np.sum(intersection) / np.sum(union)
    return iou

def pixel_accuracy1(true_mask, pred_mask):
    """
    Calculate the Pixel Accuracy between the true and predicted segmentation masks.
    
    Parameters:
    - true_mask: numpy array of the ground truth segmentation mask.
    - pred_mask: numpy array of the predicted segmentation mask.
    
    Returns:
    - accuracy: The Pixel Accuracy as a float.
    """
    correct = np.sum(true_mask == pred_mask)
    total = true_mask.size
    accuracy = correct / total
    return accuracy

def dice_coefficient(true_mask, pred_mask):
    """
    Calculate the Dice Coefficient between two binary masks.
    
    Parameters:
    - true_mask: numpy array of the ground truth segmentation mask.
    - pred_mask: numpy array of the predicted segmentation mask.
    
    Returns:
    - dice: The Dice Coefficient as a float.
    """
    # Calculate intersection and union
    intersection = np.sum(pred_mask * true_mask)
    union = np.sum(pred_mask) + np.sum(true_mask)
    
    # Calculate Dice Coefficient
    # Use a small epsilon to avoid division by zero
    epsilon = 1e-6
    dice = (2. * intersection + epsilon) / (union + epsilon)
    
    return dice

f=1024
hr_data=1
images_path = str(two_up)+'/data/skinISBI2016/lr_resize256/images/test/'
masks_path = str(two_up)+'/data/skinISBI2016/lr_resize256/labels/test/'
preds_path = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/nospatial/skin/backimg'

all_images = sorted(os.listdir(images_path))  
print(all_images)
all_masks = sorted(os.listdir(masks_path))  
all_preds = sorted(os.listdir(preds_path))  


for ind,file_name in enumerate(all_preds):
    pred_path = preds_path+'/'+file_name
    # if file_name[-6:-5] == "_":
    #     file_name = file_name[:-2]
    print(file_name)
    if 'skin' in pred_path:
        img_name = file_name[:-4]+'.jpg'
        mask_name = file_name[:-4]+'_Segmentation.png'
    elif 'busi' or 'BUSI' in pred_path:
        img_name = file_name[:-4]+'.png'
        mask_name = file_name[:-4]+'_mask.png'
    elif 'brain' in pred_path:
        img_name = file_name[:-4]+'.jpg'
        mask_name = file_name[:-4]+'_mask.png'
        
    print(img_name)
    print(mask_name)
    
    img_path = images_path + '/' + img_name
    mask_path = masks_path + '/' + mask_name
    img_basename = os.path.basename(img_path)    

#     m,n = image.size

    imgA = cv2.imread(pred_path) 
    print(mask_path)
    imgB = cv2.imread(mask_path) 
    imgC = cv2.imread(img_path)
    print(imgC.shape) 
    imgC = cv2.cvtColor(imgC, cv2.COLOR_BGR2RGB)
    

#     imgA = imgA[:,:,0]
#     imgA = np.squeeze(imgA)
#     imgA = imgA /255

#     imgA = np.repeat(imgA[..., np.newaxis], 3, axis=2)
#     imgB = np.repeat(imgB[..., np.newaxis], 3, axis=2)
                                

    
    imgA = cv2.resize(imgA, (f, f), 
               interpolation = cv2.INTER_CUBIC)
    
    imgB = cv2.resize(imgB, (f, f), 
               interpolation = cv2.INTER_LINEAR)
    
    imgC = cv2.resize(imgC, (f, f), 
               interpolation = cv2.INTER_LINEAR)
    
#     re = np.concatenate((imgA,imgB,imgC),1)
#     plt.imshow(re)
#     plt.show()
    
    true_mask = imgB[:,:,0]/255
    pred_mask = imgA[:,:,0]/255
  
    dice = dice_coefficient(true_mask, pred_mask)
    dice_score.append(dice)
                                
    pa = pixel_accuracy1(true_mask, pred_mask)
    pa_score.append(pa)
    
    IoU = iou_score(true_mask, pred_mask)
    IoU_score.append(IoU)

a = np.mean(dice_score)
a_std = np.std(dice_score)

b = np.mean(pa_score)
b_std = np.std(pa_score)

c = np.mean(IoU_score)
c_std = np.std(IoU_score)



print("Dice +/- std is {} +/- {}".format(a, a_std))
print("PA +/- std is {} +/- {}".format(b, b_std))
print("IoU +/- std is {} +/- {}".format(c, c_std))
0.8750115674731892
0.7910846965956972

# skin no sptial
# Dice +/- std is 0.7355409493937558 +/- 0.19058172343206511
# PA +/- std is 0.8423558288479444 +/- 0.15486277425187148
# IoU +/- std is 0.6182626299553784 +/- 0.2057098069550139
# no ECS
# Dice +/- std is 0.7413898417320871 +/- 0.1812637309662157
# PA +/- std is 0.8523940415793398 +/- 0.14527264584313945
# IoU +/- std is 0.6231862893166763 +/- 0.1974614429880092
# proposed
# Dice +/- std is 0.7654527057560561 +/- 0.18092891687087498
# PA +/- std is 0.8660041805899581 +/- 0.14017751226796046
# IoU +/- std is 0.6548872958789764 +/- 0.20364670330594375
#
# brain
# no slef
# Dice +/- std is 0.7618128680309261 +/- 0.17742230122719993
# PA +/- std is 0.8790586507208994 +/- 0.13675078863944948
# IoU +/- std is 0.6540859719443277 +/- 0.1979416465905016
# no spatial
# Dice +/- std is 0.7599389743696451 +/- 0.17448778015098698
# PA +/- std is 0.8886249129034022 +/- 0.1333893622314929
# IoU +/- std is 0.6545986279608756 +/- 0.19332178684218487
# no ECS
# Dice +/- std is 0.759095735910927 +/- 0.1722322455540364
# PA +/- std is 0.8964728418521363 +/- 0.12999998498797208
# IoU +/- std is 0.655241622438505 +/- 0.18989601922278526
#
# BUSI
# noself
# Dice +/- std is 0.7955091088365002 +/- 0.23175763852784517
# PA +/- std is 0.958904254436493 +/- 0.05175518357197886
# IoU +/- std is 0.7130945966168454 +/- 0.23306471925319824
# no spatial
# Dice +/- std is 0.7876971851073942 +/- 0.23488616552944186
# PA +/- std is 0.9581023573875427 +/- 0.05224418402983381
# IoU +/- std is 0.7044953598433205 +/- 0.2360576355225836
# no ECS
# Dice +/- std is 0.7862082855828741 +/- 0.23402124519982717
# PA +/- std is 0.9579276363054912 +/- 0.05203356681356098
# IoU +/- std is 0.7026161691005074 +/- 0.23486655274069296

# # display res compare

# # ###skin
# f=1024
# # images_path = "../data/skinISBI2016/hr_resize1024/images/test"
# images_path = "../data_seg_res/final/skin_overlay"
# masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"

# sr_preds_path = '../data_seg_res/final/yolo_res_skin_lr_region_sr_to_img_ours/'

# lr_preds_path = '../data_seg_res/final/yolo_res_skin_lr_region_to_img/'
# mrcnn_preds_path = '../data_seg_res/final/mrcnn_skin_lr_3/'

# full_lr_preds_path = '../data_seg_res/final/skin_lr/'
# unet2p_lr_preds_path = '../data_seg_res/final/skin_2p'
# unet3p_lr_preds_path = '../data_seg_res/final/skin_3p/'
# swin_lr_preds_path = '../data_seg_res/final/skin_swin/'

###brain
f=256
# images_path = "../data/brain_mri/hr/images/test"
images_path = "../data_seg_res/final/brain_overlay"
masks_path = "../data/brain_mri/hr/labels/test"
sr_preds_path = '../data_seg_res/final/yolo_res_brain_lr_region_sr_to_img_ours/'

lr_preds_path = '../data_seg_res/final/yolo_res_brain_lr_region_to_img/'
mrcnn_preds_path = '../data_seg_res/final/mrcnn_brain_lr/'

full_lr_preds_path = '../data_seg_res/final/brain_lr/'
unet2p_lr_preds_path = '../data_seg_res/final/brain_2p'
unet3p_lr_preds_path = '../data_seg_res/final/brain_3p/'
swin_lr_preds_path = '../data_seg_res/final/brain_swin/'

# ###busi
# f=512
# # images_path = "../data/BUSI/hr_resize512/images/test"
# images_path = "../data_seg_res/final/busi_overlay"
# masks_path = "../data/BUSI/hr_resize512/labels/test"
# sr_preds_path = '../data_seg_res/final/yolo_res_busi_lr_region_sr_to_img_ours/'

# lr_preds_path = '../data_seg_res/final/yolo_res_busi_lr_region_to_img/'
# mrcnn_preds_path = '../data_seg_res/final/mrcnn_busi_lr/'

# full_lr_preds_path = '../data_seg_res/final/busi_lr/'

# unet2p_lr_preds_path = '../data_seg_res/final/busi_2p/'
# unet3p_lr_preds_path = '../data_seg_res/final/busi_3p/'
# swin_lr_preds_path = '../data_seg_res/final/busi_swin/'


all_preds = sorted(os.listdir(sr_preds_path))  


for ind,file_name in enumerate(all_preds):
    pred_path = sr_preds_path+'/'+file_name

    print(file_name)
    if 'skin' in pred_path:
        img_name = file_name[:-4]+'.jpg'
        mask_name = file_name[:-4]+'_Segmentation.png'
    elif 'busi' in pred_path:
        img_name = file_name[:-4]+'.png'
        mask_name = file_name[:-4]+'_mask.png'
    elif 'brain' in pred_path:
        img_name = file_name[:-4]+'.jpg'
        mask_name = file_name[:-4]+'_mask.png'
        
    print(img_name)
    print(mask_name)
    
    img_path = images_path + '/' + img_name
    mask_path = masks_path + '/' + mask_name
    lr_path = lr_preds_path+'/'+file_name
#     print(img_path)
    if 'busi' in pred_path:
        mrcnn_path = mrcnn_preds_path+'/'+file_name[:-4]+'.png'
    else:
        mrcnn_path = mrcnn_preds_path+'/'+file_name[:-4]+'.jpg'
        
    full_lr_path = full_lr_preds_path+'/'+file_name
    unet2p_lr_path = unet2p_lr_preds_path+'/'+file_name
#     print(unet2p_lr_path)
    unet3p_lr_path = unet3p_lr_preds_path+'/'+file_name
    swin_lr_path = swin_lr_preds_path+'/'+file_name
    
    img_basename = os.path.basename(img_path)    

    

    sr_pred = cv2.imread(pred_path) 
    gt = cv2.imread(mask_path)  
    img = cv2.imread(img_path)

    lr_pred = cv2.imread(lr_path) 
    unet2p_lr_pred = cv2.imread(unet2p_lr_path) 
    unet3p_lr_pred = cv2.imread(unet3p_lr_path) 
    swin_lr_pred = cv2.imread(swin_lr_path) 

    mrcnn_pred = cv2.imread(mrcnn_path) 
    full_lr_pred = cv2.imread(full_lr_path) 
    
    mrcnn_pred = cv2.resize(mrcnn_pred, (f, f), 
           interpolation = cv2.INTER_LINEAR) 
    full_lr_pred = cv2.resize(full_lr_pred, (f, f), 
           interpolation = cv2.INTER_LINEAR) 
    unet2p_lr_pred = cv2.resize(unet2p_lr_pred, (f, f), 
           interpolation = cv2.INTER_LINEAR) 
    unet3p_lr_pred = cv2.resize(unet3p_lr_pred, (f, f), 
           interpolation = cv2.INTER_LINEAR)
    swin_lr_pred = cv2.resize(swin_lr_pred, (f, f), 
           interpolation = cv2.INTER_CUBIC)
    
    
    ##############calculate dice
    true_mask = gt[:,:,0]/255
    
    full_lr_pred_mask = full_lr_pred[:,:,0]/255
    full_lr_dice = dice_coefficient(true_mask, full_lr_pred_mask)
    
    sr_pred_mask = sr_pred[:,:,0]/255
    sr_dice = dice_coefficient(true_mask, sr_pred_mask)
    
    lr_pred_mask = lr_pred[:,:,0]/255
    lr_dice = dice_coefficient(true_mask, lr_pred_mask)


    unet2p_lr_pred_mask = unet2p_lr_pred[:,:,0]/255
    unet2p_dice = dice_coefficient(true_mask, unet2p_lr_pred_mask)
    
    unet3p_lr_pred_mask = unet3p_lr_pred[:,:,0]/255
    unet3p_dice = dice_coefficient(true_mask, unet3p_lr_pred_mask)
    
    swin_lr_pred_mask = swin_lr_pred[:,:,0]/255
    swin_dice = dice_coefficient(true_mask, swin_lr_pred_mask)
    
    mrcnn_pred_mask = mrcnn_pred[:,:,0]/255
    mrcnn_dice = dice_coefficient(true_mask, mrcnn_pred_mask)
    
    #########################################
    
    if np.max((sr_dice,lr_dice,full_lr_dice,mrcnn_dice,unet2p_dice,unet3p_dice,swin_dice))==sr_dice:
#         re = np.concatenate((img,gt,sr_pred,lr_pred,hr_pred,mrcnn_pred),1)
#         plt.imshow(re)
#         plt.show()
#         print('sr_dice:',sr_dice)
#         print('lr_dice:',lr_dice)
#         print('hr_dice:',hr_dice)
#         print('mrcnn_dice:',mrcnn_dice)

#     re = np.concatenate((img,full_lr_pred,full_hr_pred,lr_region_pred,gt),1)
        re = np.concatenate((img,full_lr_pred,unet2p_lr_pred,unet3p_lr_pred,swin_lr_pred,mrcnn_pred,lr_pred,sr_pred),1)
        plt.imshow(re)
        plt.show()

        outpath = '../analysis_out/final/brain/'+ file_name
        cv2.imwrite(outpath,re)

img = cv2.imread('../data_seg_res/final/skin_overlay/ISIC_0000002.jpg')

img.shape

# # superimpose contour (GT) over original img

import numpy as np
import cv2

images_path = "../data/brain_mri/hr/images/test"
masks_path = "../data/brain_mri/hr/labels/test"
# images_path = "../data/skinISBI2016/hr_resize1024/images/test"
# masks_path = "../data/skinISBI2016/hr_resize1024/labels/test"
# images_path = "../data/BUSI/hr_resize512/images/test"
# masks_path = "../data/BUSI/hr_resize512/labels/test"

all_preds = sorted(os.listdir(images_path))  


for ind,file_name in enumerate(all_preds):
    print(file_name)
    if 'skin' in images_path:
        img_name = file_name[:-4]+'.jpg'
        mask_name = file_name[:-4]+'_Segmentation.png'
    elif 'BUSI' in images_path:
        img_name = file_name[:-4]+'.png'
        mask_name = file_name[:-4]+'_mask.png'
    elif 'brain' in images_path:
        img_name = file_name[:-4]+'.jpg'
        mask_name = file_name[:-4]+'_mask.png'
        

    
    img_path = images_path + '/' + img_name
    mask_path = masks_path + '/' + mask_name
    
    print(img_path)
    print(mask_path)    
    
    # Load images as greyscale but make main RGB so we can annotate in colour
    seg  = cv2.imread(mask_path,cv2.IMREAD_GRAYSCALE)
    main = cv2.imread(img_path)
#     main = cv2.cvtColor(main,cv2.COLOR_GRAY2BGR)

    # Dictionary giving RGB colour for label (segment label) - label 1 in red, label 2 in yellow
    RGBforLabel = { 1:(255,255,0),2:(0,0,255)}

    # Find external contours
    contours,_ = cv2.findContours(seg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)

    # Iterate over all contours
    for i,c in enumerate(contours):
        # Find mean colour inside this contour by doing a masked mean
        mask = np.zeros(seg.shape, np.uint8)
        cv2.drawContours(mask,[c],-1,255, -1)
        # DEBUG: cv2.imwrite(f"mask-{i}.png",mask)
        mean,_,_,_ = cv2.mean(seg, mask=mask)
        # DEBUG: print(f"i: {i}, mean: {mean}")

        # Get appropriate colour for this label
        label = 2 if mean > 1.0 else 1
        print(label)
        colour = RGBforLabel.get(label)
        # DEBUG: print(f"Colour: {colour}")

        # Outline contour in that colour on main image, line thickness=1
        cv2.drawContours(main,[c],-1,colour,5)

    
    # Save result
    outpath = '../data_seg_res/final/brain_overlay/'+ file_name
    print(outpath)
    cv2.imwrite(outpath,main)

import matplotlib.pyplot as plt

image = plt.imread(img_path)
mask = plt.imread(mask_path)

fig, ax = plt.subplots()
ax.imshow(image, cmap='gray')
ax.imshow(mask, cmap='gray', alpha=0.5)
fig.show()
fig.savefig('overlapped.png')

cv2.imshow(main)
