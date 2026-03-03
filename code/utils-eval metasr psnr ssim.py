# Converted from utils-eval metasr psnr ssim.ipynb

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
import imageio
import logging
import glob 

from PIL import Image
import math
from skimage.metrics import structural_similarity
from sewar.full_ref import vifp
from skimage.filters import sobel
from skimage.metrics import structural_similarity as ssim
from skimage.feature import local_binary_pattern

%matplotlib inline
plt.rcParams['figure.figsize'] = (10.0, 8.0) # set default size of plots
plt.rcParams['image.interpolation'] = 'nearest'
plt.rcParams['image.cmap'] = 'gray'

%load_ext autoreload
%autoreload 2

# # os.environ["CUDA_VISIBLE_DEVICES"] = "2"
# device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

import glob 
cwd = os.getcwd()

in_files = sorted(glob.glob('./metasr/SkinCross1Test/HR/*.jpg'))
lr_files = sorted(glob.glob('./metasr/SkinCross1Test/LR_bicubic/noiseX1.00srX4.00/*.jpg'))
sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_skin_test/results/*.png'))

# in_files = sorted(glob.glob('./metasr/BrainCross1Test/HR/*.jpg'))
# lr_files = sorted(glob.glob('./metasr/BrainCross1Test/LR_bicubic/noiseX1.00srX4.00/*.jpg'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_brain_test/results/*.png'))

# in_files = sorted(glob.glob('./metasr/BUSICross1Test/HR/*.png'))
# lr_files = sorted(glob.glob('./metasr/BUSICross1Test/LR_bicubic/noiseX1.00srX4.00/*.png'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_busi_test/results/*.png'))

# for i in range(200,506):
for i in range(len(in_files)):

    filename = in_files[i]
    res_filename = sr_res_imgs[i]
    lr_filename = lr_files[i]
#     compare = tocompare[i]
#     compareimg = Image.open(compare)
    img = cv2.imread(filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    sr_res = cv2.imread(res_filename)
    sr_res = cv2.cvtColor(sr_res, cv2.COLOR_BGR2RGB)
    lr = cv2.imread(lr_filename)
    lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB)
    lr = cv2.resize(lr,(img.shape[0],img.shape[1]),interpolation = cv2.INTER_AREA)
    re = np.concatenate((lr,sr_res,img),1)
    
    plt.imshow(re)
    plt.show()
    
    

#     save_path = './res_transformer/test_multi/' + os.path.basename(filename)
#     print(save_path)

#     cv2.imwrite(save_path, mask/3*255)

len(sr_res_imgs)
# img.shape

# # eval

def mse(imageA, imageB):
    # the 'Mean Squared Error' between the two images is the
    # sum of the squared difference between the two images;
    # NOTE: the two images must have the same dimension
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1] * imageA.shape[2])
    return err

def psnr(imageA, imageB):
    mse_value = mse(imageA, imageB)
    if mse_value == 0:  # MSE is zero means no noise is present in the signal .
                      # Therefore PSNR have no importance.
        return 100
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse_value))
    return psnr

# # eval interpolation

psnr_res=[]
ssim_res=[]
psnr_res_lr=[]
ssim_res_lr=[]
vif_res=[]
edge_res = []
texture_res=[]

hr_files = sorted(glob.glob('./metasr/SkinCross1Test/HR/*.jpg'))
lr_files = sorted(glob.glob('./metasr/SkinCross1Test/LR_bicubic/noiseX1.00srX4.00/*.jpg'))
sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_skin_test/results/*.png'))

# hr_files = sorted(glob.glob('./metasr/BrainCross1Test/HR/*.jpg'))
# lr_files = sorted(glob.glob('./metasr/BrainCross1Test/LR_bicubic/noiseX1.00srX4.00/*.jpg'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_brain_test/results/*.png'))

# hr_files = sorted(glob.glob('./metasr/BUSICross1Test/HR/*.png'))
# lr_files = sorted(glob.glob('./metasr/BUSICross1Test/LR_bicubic/noiseX1.00srX4.00/*.png'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_busi_test/results/*.png'))

for i in range(len(hr_files)):
    if i%10==0:
        print(i)
    filename = lr_files[i]
    hr_filename = hr_files[i]
    res_filename = sr_res_imgs[i]



    
    lr = cv2.imread(filename)
    lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB)
    sr_res = cv2.imread(res_filename)
    sr_res = cv2.cvtColor(sr_res, cv2.COLOR_BGR2RGB)
    hr = cv2.imread(hr_filename)
    hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)
    

    lr = cv2.resize(lr,(hr.shape[0],hr.shape[1]),interpolation = cv2.INTER_AREA)

    psnr_score = psnr(hr,lr)
    (ssim_score, diff) = structural_similarity(hr,lr, full=True,channel_axis=2)
    
    psnr_score = psnr(hr,sr_res)
    (ssim_score, diff) = structural_similarity(sr_res,hr, full=True,channel_axis=2)

    psnr_res.append(psnr_score)
    ssim_res.append(ssim_score)


    psnr_score_lr = psnr(lr,hr)
    (ssim_score_lr, diff) = structural_similarity(lr,hr, full=True,channel_axis=2)

    psnr_res_lr.append(psnr_score_lr)
    ssim_res_lr.append(ssim_score_lr)
    
#     vif_score = vifp(img, lr)
    
#     edge_original = sobel(img)
#     edge_super_resolved = sobel(lr)
#     # You can calculate SSIM or MSE between the edge maps for a basic measure of edge preservation
#     edge_ssim = ssim(edge_original, edge_super_resolved, data_range=1,full=True,channel_axis=2)

#     # Texture analysis using LBP
#     img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) 
#     lr_gray = cv2.cvtColor(lr, cv2.COLOR_RGB2GRAY) 
#     pattern_original = local_binary_pattern(img_gray, P=8, R=1, method='uniform')
#     pattern_super_resolved = local_binary_pattern(lr_gray, P=8, R=1, method='uniform')
#     # Comparing texture patterns
#     texture_ssim = ssim(pattern_original, pattern_super_resolved,data_range=9)


#     psnr_res.append(psnr_score)
#     ssim_res.append(ssim_score)
#     vif_res.append(vif_score)
#     edge_res.append(edge_ssim)
#     texture_res.append(texture_ssim)

psnr_mean = np.mean(psnr_res)
psnr_std = np.std(psnr_res)

ssim_mean = np.mean(ssim_res)
ssim_std = np.std(ssim_res)

psnr_mean_lr = np.mean(psnr_res_lr)
psnr_std_lr = np.std(psnr_res_lr)

ssim_mean_lr = np.mean(ssim_res_lr)
ssim_std_lr = np.std(ssim_res_lr)
print("PSNR +/- std is {} +/- {}".format(psnr_mean, psnr_std))
print("SSIM +/- std is {} +/- {}".format(ssim_mean, ssim_std))
print("PSNR +/- std is {} +/- {}".format(psnr_mean_lr, psnr_std_lr))
print("SSIM +/- std is {} +/- {}".format(ssim_mean_lr, ssim_std_lr))

psnr_mean = np.mean(psnr_res)
psnr_std = np.std(psnr_res)

ssim_mean = np.mean(ssim_res)
ssim_std = np.std(ssim_res)

vif_mean = np.mean(vif_res)
vif_std = np.std(vif_res)

# edge_mean = np.mean(edge_res)
texture_mean = np.mean(texture_res)
texture_std = np.std(texture_res)


print("PSNR +/- std is {} +/- {}".format(psnr_mean, psnr_std))
print("SSIM +/- std is {} +/- {}".format(ssim_mean, ssim_std))
print("VIF +/- std is {} +/- {}".format(vif_mean, vif_std))
print("Texture +/- std is {} +/- {}".format(texture_mean, texture_std))


# # eval sr result

psnr_res=[]
ssim_res=[]
vif_res=[]
edge_res = []
texture_res=[]

for i in range(len(in_files)):
    if i%10==0:
        print(i)
    filename = in_files[i]
    res_filename = sr_res_imgs[i]
#     compare = tocompare[i]
#     compareimg = Image.open(compare)
    img = cv2.imread(filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    sr_res = cv2.imread(res_filename)
    sr_res = cv2.cvtColor(sr_res, cv2.COLOR_BGR2RGB)
    
    psnr_score = psnr(img,sr_res)
    (ssim_score, diff) = structural_similarity(img,sr_res, full=True,channel_axis=2)
    
    psnr_res.append(psnr_score)
    ssim_res.append(ssim_score)
    
#     vif_score = vifp(img, lr)
    
#     edge_original = sobel(img)
#     edge_super_resolved = sobel(lr)
#     # You can calculate SSIM or MSE between the edge maps for a basic measure of edge preservation
#     edge_ssim = ssim(edge_original, edge_super_resolved, data_range=1,full=True,channel_axis=2)

#     # Texture analysis using LBP
#     img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) 
#     lr_gray = cv2.cvtColor(lr, cv2.COLOR_RGB2GRAY) 
#     pattern_original = local_binary_pattern(img_gray, P=8, R=1, method='uniform')
#     pattern_super_resolved = local_binary_pattern(lr_gray, P=8, R=1, method='uniform')
#     # Comparing texture patterns
#     texture_ssim = ssim(pattern_original, pattern_super_resolved,data_range=9)


    psnr_res.append(psnr_score)
    ssim_res.append(ssim_score)
#     vif_res.append(vif_score)
#     edge_res.append(edge_ssim)
#     texture_res.append(texture_ssim)

psnr_mean = np.mean(psnr_res)
psnr_std = np.std(psnr_res)

ssim_mean = np.mean(ssim_res)
ssim_std = np.std(ssim_res)

vif_mean = np.mean(vif_res)
vif_std = np.std(vif_res)

# edge_mean = np.mean(edge_res)
texture_mean = np.mean(texture_res)
texture_std = np.std(texture_res)


print("PSNR +/- std is {} +/- {}".format(psnr_mean, psnr_std))
print("SSIM +/- std is {} +/- {}".format(ssim_mean, ssim_std))
print("VIF +/- std is {} +/- {}".format(vif_mean, vif_std))
print("Texture +/- std is {} +/- {}".format(texture_mean, texture_std))

n, bins, patches = plt.hist(psnr_res)
plt.show()

n, bins, patches = plt.hist(ssim_res)
plt.show()

psnr(img,sr_res)

from skimage.metrics import structural_similarity

(score, diff) = structural_similarity(img,sr_res, full=True,channel_axis=2)
score

# # LR HR SR

import glob 
cwd = os.getcwd()

# in_files = sorted(glob.glob('./data/skinISBI2016/skin_yolo_res/images/test/*.png'))
# hr_files = sorted(glob.glob('./data/skinISBI2016/skin_yolo_res_hr/images/test/*.png'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_yolo_skin_test/results/*.png'))

in_files = sorted(glob.glob('./data/brain_mri/brain_yolo_res/images/test/*.png'))
hr_files = sorted(glob.glob('./data/brain_mri/brain_yolo_res_hr/images/test/*.png'))
sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_yolo_brain_test/results/*.png'))

# in_files = sorted(glob.glob('./data/BUSI/busi_yolo_res/images/test/*.png'))
# hr_files = sorted(glob.glob('./data/BUSI/busi_yolo_res_hr/images/test/*.png'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_yolo_busi_test/results/*.png'))

# for i in range(200,506):
for i in range(len(in_files)):
    
    
    filename = in_files[i]
    res_filename = sr_res_imgs[i]
    hr_filename = hr_files[i]
    

    path_sr_pre = res_filename.split("srx")[1]
    path_sr = path_sr_pre.split("_")[0]

    if float(path_sr)>2:
            
        print(filename)
        print(res_filename)
        print(hr_filename)

        lr = cv2.imread(filename)
        lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB)
        sr_res = cv2.imread(res_filename)
        sr_res = cv2.cvtColor(sr_res, cv2.COLOR_BGR2RGB)
        hr = cv2.imread(hr_filename)
        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)

        scale0 = int(sr_res.shape[0]/lr.shape[0])
        scale1 = int(sr_res.shape[0]/lr.shape[1])            
        lr = lr[3:-3,3:-3]

        shift0 = int(3*scale0)
        shift1 = int(3*scale1)
        sr_res = sr_res[shift0:-shift0,shift1:-shift1]

        lr = cv2.resize(lr,(hr.shape[1],hr.shape[0]),interpolation = cv2.INTER_NEAREST)
        sr_res = cv2.resize(sr_res,(hr.shape[1],hr.shape[0]),interpolation = cv2.INTER_NEAREST)
        
#         kernel = np.ones((5,5),np.float32)/25
#         sr_res = cv2.filter2D(sr_res,-1,kernel)


        re = np.concatenate((lr,sr_res,hr),1)

        plt.imshow(re)
        plt.show()

import glob 
cwd = os.getcwd()

# in_files = sorted(glob.glob('./data/skinISBI2016/skin_yolo_res/images/test/*.png'))
# hr_files = sorted(glob.glob('./data/skinISBI2016/skin_yolo_res_hr/images/test/*.png'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_yolo_skin_test/results/*.png'))

in_files = sorted(glob.glob('./data/brain_mri/brain_yolo_res/images/test/*.png'))
hr_files = sorted(glob.glob('./data/brain_mri/brain_yolo_res_hr/images/test/*.png'))
sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_yolo_brain_test/results/*.png'))

# in_files = sorted(glob.glob('./data/BUSI/busi_yolo_res/images/test/*.png'))
# hr_files = sorted(glob.glob('./data/BUSI/busi_yolo_res_hr/images/test/*.png'))
# sr_res_imgs = sorted(glob.glob('./metasr/experiment/metarcan_yolo_busi_test/results/*.png'))

psnr_res=[]
ssim_res=[]
psnr_res_lr=[]
ssim_res_lr=[]
vif_res=[]
edge_res = []
texture_res=[]

for i in range(len(in_files)):
    if i%10==0:
        print(i)
    filename = in_files[i]
    hr_filename = hr_files[i]
    res_filename = sr_res_imgs[i]
#     compare = tocompare[i]
#     compareimg = Image.open(compare)
    path_sr_pre = res_filename.split("srx")[1]
    path_sr = path_sr_pre.split("_")[0]

    if float(path_sr)>1:
    
        lr = cv2.imread(filename)
        lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB)
        sr_res = cv2.imread(res_filename)
        sr_res = cv2.cvtColor(sr_res, cv2.COLOR_BGR2RGB)
        hr = cv2.imread(hr_filename)
        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)

        scale0 = int(sr_res.shape[0]/lr.shape[0])
        scale1 = int(sr_res.shape[0]/lr.shape[1])            
        lr = lr[3:-3,3:-3]

        shift0 = int(3*scale0)
        shift1 = int(3*scale1)
        sr_res = sr_res[shift0:-shift0,shift1:-shift1]

        lr = cv2.resize(lr,(hr.shape[1],hr.shape[0]),interpolation = cv2.INTER_NEAREST)
        sr_res = cv2.resize(sr_res,(hr.shape[1],hr.shape[0]),interpolation = cv2.INTER_NEAREST)
        
        kernel = np.ones((5,5),np.float32)/25
        sr_res = cv2.filter2D(sr_res,-1,kernel)

        psnr_score = psnr(hr,sr_res)
        (ssim_score, diff) = structural_similarity(sr_res,hr, full=True,channel_axis=2)

        psnr_res.append(psnr_score)
        ssim_res.append(ssim_score)


        psnr_score_lr = psnr(lr,hr)
        (ssim_score_lr, diff) = structural_similarity(lr,hr, full=True,channel_axis=2)

        psnr_res_lr.append(psnr_score_lr)
        ssim_res_lr.append(ssim_score_lr)
    

psnr_mean = np.mean(psnr_res)
psnr_std = np.std(psnr_res)

ssim_mean = np.mean(ssim_res)
ssim_std = np.std(ssim_res)

psnr_mean_lr = np.mean(psnr_res_lr)
psnr_std_lr = np.std(psnr_res_lr)

ssim_mean_lr = np.mean(ssim_res_lr)
ssim_std_lr = np.std(ssim_res_lr)
print("PSNR +/- std is {} +/- {}".format(psnr_mean, psnr_std))
print("SSIM +/- std is {} +/- {}".format(ssim_mean, ssim_std))
print("PSNR +/- std is {} +/- {}".format(psnr_mean_lr, psnr_std_lr))
print("SSIM +/- std is {} +/- {}".format(ssim_mean_lr, ssim_std_lr))

sr_res.shape

np.max((lr.shape[0],lr.shape[1]))

scale
