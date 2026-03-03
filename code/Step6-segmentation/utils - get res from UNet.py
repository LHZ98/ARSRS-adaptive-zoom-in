# Converted from utils - get res from UNet.ipynb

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

%matplotlib inline
plt.rcParams['figure.figsize'] = (10.0, 8.0) # set default size of plots
plt.rcParams['image.interpolation'] = 'nearest'
plt.rcParams['image.cmap'] = 'gray'

%load_ext autoreload
%autoreload 2

# os.environ["CUDA_VISIBLE_DEVICES"] = "2"
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

from unet import UNet,Unet_cross_scale_transformer,Unet_cross_scale_transformer_nospatial,Unet_cross_scale_transformer_noself

channel = 1
model = Unet_cross_scale_transformer_noself(n_channels=channel, n_classes=2)
# model = Unet_cross_scale_transformer_nospatial(n_channels=channel, n_classes=2)
# model = UNet(n_channels=channel, n_classes=2)

# PATH = os.getcwd() + '/checkpoints_brain_hr' + '/checkpoint.pth' 
# PATH = os.getcwd() + '/checkpoints_brain_lr' + '/checkpoint.pth' 
datatype = "BUSI"
abtype = "noself"

# PATH = os.getcwd() + '/checkpoints_skin_hr' + '/checkpoint.pth' 
PATH = os.getcwd() + '/ablation/' + abtype + '/' + datatype + '/checkpoint_epoch200.pth' 


# PATH = os.getcwd() + '/checkpoints_busi_hr' + '/checkpoint.pth' 
# PATH = os.getcwd() + '/checkpoints_busi_lr' + '/checkpoint.pth' 




PATH


model.load_state_dict(torch.load(PATH, map_location=device))
model.to(device=device)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
total_params

import argparse
import logging
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from utils.data_loading import BasicDataset
from utils.data_loading_1channel import BasicDataset as BasicDataset1channel

from unet import UNet
# from utils.utils import plot_img_and_mask

def predict_img(net,
                full_img,
                device,
                scale_factor,
                out_threshold=0.5):
    net.eval()
#     if channel ==1:
#         img = torch.from_numpy(BasicDataset1channel.preprocess(None, full_img, scale_factor, is_mask=False))
#     elif channel ==3:
    img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))

    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)


    with torch.no_grad():
        output = net(img).cpu()
#         output = F.interpolate(output, (full_img.size[1], full_img.size[0]), mode='bilinear')
#         print(output.shape)
        if net.n_classes > 1:
            mask = output.argmax(dim=1)
        else:
            mask = torch.sigmoid(output) > out_threshold
    return mask[0].long().squeeze().numpy()

# # test

import glob 
import pathlib

cwd = os.getcwd()

# busi hr 
size = 256  #image scale or image size
in_files = sorted(glob.glob('/media/yuganlab/easystore1/projects collection/4adaptivesr/data/BUSI/small_region_hr512/images/test/*.png'))
gt_files = sorted(glob.glob('/media/yuganlab/easystore1/projects collection/4adaptivesr/data/BUSI/small_region_hr512/labels/test/*.png'))

# size = 256
# in_files = sorted(glob.glob('/media/yuganlab/easystore1/projects collection/4adaptivesr/data/skinISBI2016/hr_resize1024/images/test/*.jpg'))
# gt_files = sorted(glob.glob('/media/yuganlab/easystore1/projects collection/4adaptivesr/data/skinISBI2016/hr_resize1024/labels/test/*.png'))

# size = 128
# in_files = sorted(glob.glob('/media/yuganlab/easystore1/projects collection/4adaptivesr/data/brain_mri/small_region_hr/images/test/*.jpg'))
# gt_files = sorted(glob.glob('/media/yuganlab/easystore1/projects collection/4adaptivesr/data/brain_mri/small_region_hr/labels/test/*.png'))
print(in_files)
out_path = 'ablation/' + abtype + '/' + datatype + '/pred/'

# # busi lr region yolores
# size = 128  #image scale or image size
# in_files = sorted(glob.glob('../data/BUSI/busi_yolo_res/images/test/*.png'))
# gt_files = sorted(glob.glob('../data/BUSI/busi_yolo_res/labels/test/*.png'))
# out_path = '../data_seg_res/yolo_res_busi_lr_region/'

# # busi hr region
# size = 256  #image scale or image size
# in_files = sorted(glob.glob('../data/BUSI/small_region_hr512/images/test/*.png'))
# gt_files = sorted(glob.glob('../data/BUSI/small_region_hr512/labels/test/*.png'))
# out_path = '../data_seg_res/busi_hr_region/'

# # busi hr region yolores
# size = 256  #image scale or image size
# in_files = sorted(glob.glob('../data/BUSI/busi_yolo_res/images/test/*.png'))
# gt_files = sorted(glob.glob('../data/BUSI/busi_yolo_res/labels/test/*.png'))
# out_path = '../data_seg_res/yolo_res_busi_hr_region/'

p = pathlib.Path(out_path)
p.mkdir(parents=True, exist_ok=True)

for i in range(len(in_files)):

    filename = in_files[i]
    gt_filename = gt_files[i]
#     compare = tocompare[i]
#     compareimg = Image.open(compare)
    img = Image.open(filename)
    print(filename)
#     img = img.to(device=device)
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
    
    # re = np.concatenate((img,mask*255,gt),1)

    # plt.imshow(re)
    # plt.show()
    
    print(np.unique(mask))
    

    save_path = out_path + os.path.basename(filename)[:-4]+'.png'
#     save_path = './res_transformer/test_unet/' + os.path.basename(filename)
    print(save_path)
#     save_path = '../res_high_vacuum1_proposed/' + os.path.basename(filename)
#     save_path = '../res_high_vacuum2_proposed/' + os.path.basename(filename)
    cv2.imwrite(save_path, mask*255)

# # eval

in_files

# # yolo res sr test

import glob 
import pathlib
from PIL import Image, ImageOps
cwd = os.getcwd()

################################detect res sr 

# # brain lr region yolores
# size = 64  #image scale or image size
# in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_brain_test/results/*.png'))
# in_files_2 = '../metasr/BrainYoloRes/HR/'
# out_path = '../data_seg_res/yolo_res_brain_lr_region_sr/'

# skin lr region yolores
size = 64  #image scale or image size
in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_skin_test/results/*.png'))
in_files_2 = '../metasr/SkinYoloRes/HR/'
out_path = '../data_seg_res/yolo_res_skin_lr_region_sr/'

# # busi lr region yolores
# size = 128  #image scale or image size
# in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_busi_test/results/*.png'))
# in_files_2 = '../metasr/BUSIYoloRes/HR/'
# out_path = '../data_seg_res/yolo_res_busi_lr_region_sr/'

################################detect res sr use hr model
# # skin hr region yolores sr
# size = 128  #image scale or image size
# in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_skin_test/results/*.png'))
# in_files_2 = '../metasr/SkinYoloRes/HR/'
# out_path = '../data_seg_res/yolo_res_skin_hr_region_sr/'

# # brain hr region yolores sr
# size = 128  #image scale or image size
# in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_brain_test/results/*.png'))
# in_files_2 = '../metasr/BrainYoloRes/HR/'
# out_path = '../data_seg_res/yolo_res_brain_hr_region_sr/'

# # busi hr region yolores sr
# size = 256  #image scale or image size
# in_files = sorted(glob.glob('../metasr/experiment/metarcan_yolo_busi_test/results/*.png'))
# in_files_2 = '../metasr/BUSIYoloRes/HR/'
# out_path = '../data_seg_res/yolo_res_busi_hr_region_sr/'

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
    
    re = np.concatenate((img,mask*255),1)

    plt.imshow(re)
    plt.show()
    
    print(np.unique(mask))
    

#     save_path = out_path + os.path.basename(filename)[:-4]+'.png'
#     save_path = './res_transformer/test_unet/' + os.path.basename(filename)
    print(save_path)
#     save_path = '../res_high_vacuum1_proposed/' + os.path.basename(filename)
#     save_path = '../res_high_vacuum2_proposed/' + os.path.basename(filename)
    cv2.imwrite(save_path, mask*255)

filename

np.squeeze(mask[:,:,0]).shape

filename

path_file_out = filename.split("_noisex")[0]
os.path.basename(path_file_out)+'.png'
