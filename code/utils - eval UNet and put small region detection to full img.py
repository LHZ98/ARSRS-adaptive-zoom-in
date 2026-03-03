# Converted from utils - eval UNet and put small region detection to full img.ipynb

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

# # eval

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

def sensitivity_specificity(true_mask, pred_mask):
    """
    Calculate Sensitivity and Specificity between the ground truth and predicted segmentation masks.
    
    Parameters:
    - true_mask: numpy array of the ground truth segmentation mask.
    - pred_mask: numpy array of the predicted segmentation mask.
    
    Returns:
    - sensitivity: The Sensitivity (True Positive Rate) as a float.
    - specificity: The Specificity (True Negative Rate) as a float.
    """
    # True Positives (TP)
    TP = np.sum((pred_mask == 1) & (true_mask == 1))
    
    # True Negatives (TN)
    TN = np.sum((pred_mask == 0) & (true_mask == 0))
    
    # False Positives (FP)
    FP = np.sum((pred_mask == 1) & (true_mask == 0))
    
    # False Negatives (FN)
    FN = np.sum((pred_mask == 0) & (true_mask == 1))
    
    # Sensitivity, recall, hit rate, or true positive rate (TPR)
    sensitivity = TP / (TP + FN) if (TP + FN) else 0
    
    # Specificity, selectivity or true negative rate (TNR)
    specificity = TN / (TN + FP) if (TN + FP) else 0
    
    return sensitivity, specificity



# from scipy.spatial.distance import directed_hausdorff

# def average_hausdorff_distance(u, v):
#     """
#     Calculate the Average Hausdorff Distance between two sets of points.
    
#     Parameters:
#     - u, v: Two sets of points representing the boundaries of the segmented areas.
    
#     Returns:
#     - avg_hausdorff_distance: The Average Hausdorff Distance as a float.
#     """
#     d_forward = np.mean([np.min(np.linalg.norm(u - v_point, axis=1)) for v_point in v])
#     d_backward = np.mean([np.min(np.linalg.norm(v - u_point, axis=1)) for u_point in u])
#     avg_hausdorff_distance = max(d_forward, d_backward)
#     return avg_hausdorff_distance

# def find_contours(binary_mask):
#     """
#     Find contours in a binary mask.
    
#     Parameters:
#     - binary_mask: Binary mask of the segmented area.
    
#     Returns:
#     - contours: Array of contour points.
#     """
#     # Find contours
#     contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     # Extract contour points
#     contour_points = np.vstack(contours[i] for i in range(len(contours))).squeeze()
#     return contour_points

from sklearn.metrics import cohen_kappa_score

def calculate_kappa(true_mask, pred_mask):
    """
    Calculate Cohen's Kappa for segmentation performance.
    
    Parameters:
    - true_mask: numpy array of the ground truth segmentation mask.
    - pred_mask: numpy array of the predicted segmentation mask.
    
    Both masks should be binary arrays where the object of interest is 1 and the background is 0.
    
    Returns:
    - kappa: Cohen's Kappa score as a float.
    """
    # Flatten the masks to convert them from 2D images to 1D arrays
    true_mask_flat = true_mask.ravel()
    pred_mask_flat = pred_mask.ravel()
    
    # Calculate Cohen's Kappa
    kappa = cohen_kappa_score(true_mask_flat, pred_mask_flat)
    
    return kappa

# Average hausdorff distance
from scipy.spatial.distance import cdist
def extract_edge_points(mask):
    """
    Extract the edge points from a binary mask using OpenCV's findContours method.
    
    Parameters:
    - mask: Binary segmentation mask as a numpy array.
    
    Returns:
    - points: Numpy array of edge points.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = np.vstack(contours[i] for i in range(len(contours))).squeeze()
    return points

def average_hausdorff_distance(mask1, mask2):
    """
    Calculate the Average Hausdorff Distance between two sets of points extracted from binary masks.
    
    Parameters:
    - mask1: Binary segmentation mask as a numpy array.
    - mask2: Binary segmentation mask as a numpy array.
    
    Returns:
    - avg_hausdorff_distance: The Average Hausdorff Distance as a float.
    """
    points1 = extract_edge_points(mask1)
    points2 = extract_edge_points(mask2)
    
#     print('p1:',points1.shape)
#     print('p2:',points2.shape)
    
    # Compute the pairwise distances between points
    dist_matrix = cdist(points1, points2, 'euclidean')
    
    # Calculate the average minimum distance from points in mask1 to mask2 and vice versa
    avg_dist1_to_2 = np.mean(np.min(dist_matrix, axis=1))
    avg_dist2_to_1 = np.mean(np.min(dist_matrix, axis=0))
    
    # The Average Hausdorff Distance is the maximum of these two averages
    avg_hausdorff_distance = max(avg_dist1_to_2, avg_dist2_to_1)
    
    return avg_hausdorff_distance

import numpy as np
import matplotlib.pyplot as plt
import cv2
from eval_seg_metrics import pixel_accuracy,dice_coef,mean_accuracy
import glob

dice_score = []
pa_score = []
IoU_score=[]
sens_score = []
spec_score = []
ahd_score = []
kappa_score=[]
###########################brain
# # #brain hr 
# f = 128
# filenames_pred = sorted(glob.glob('./data_seg_res/brain_hr/*.png'))
# filenames_gt = sorted(glob.glob('./data/brain_mri/hr/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/brain_mri/hr/images/test/*.jpg'))

# brain lr downsample2x 
# f = 128
# filenames_pred = sorted(glob.glob('./data_seg_res/brain_lr/*.png'))
# filenames_gt = sorted(glob.glob('./data/brain_mri/downsample2x/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/brain_mri/downsample2x/images/test/*.jpg'))

# #brain lr smallregion 64
# f=64
# filenames_pred = sorted(glob.glob('./data_seg_res/brain_lr_small_region/*.png'))
# filenames_gt = sorted(glob.glob('./data/brain_mri/small_region_downsample2x/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/brain_mri/small_region_downsample2x/images/test/*.jpg'))

# #brain lr downsample2x maskrcnn
# f=128
# filenames_pred = sorted(glob.glob('./data_seg_res/mrcnn_brain_lr_/*.jpg'))
# filenames_gt = sorted(glob.glob('./data/brain_mri/downsample2x/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/brain_mri/downsample2x/images/test/*.jpg'))

# #brain lr smallregion 128 yolo res
# f=64
# filenames_pred = sorted(glob.glob('./data_seg_res/yolo_res_brain_lr_region/*.png'))
# filenames_gt = sorted(glob.glob('./data/brain_mri/brain_yolo_res/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/brain_mri/brain_yolo_res/images/test/*.png'))


###########################skin
# # #skin hr 512
# f = 256
# filenames_pred = sorted(glob.glob('./data_seg_res/skin_hr/*.png'))
# filenames_gt = sorted(glob.glob('./data/skinISBI2016/hr_resize1024/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/skinISBI2016/hr_resize1024/images/test/*.jpg'))

#skin lr 256
# f=256
# filenames_pred = sorted(glob.glob('./data_seg_res/skin_lr/*.png'))
# filenames_gt = sorted(glob.glob('./data/skinISBI2016/lr_resize256/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/skinISBI2016/lr_resize256/images/test/*.jpg'))

# #skin lr smallregion 128
# filenames_pred = sorted(glob.glob('./data_seg_res/skin_lr_region/*.png'))
# filenames_gt = sorted(glob.glob('./data/skinISBI2016/small_region_lr256/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/skinISBI2016/small_region_lr256/images/test/*.jpg'))

# #skin lr 256 maskrcnn
f=256
# filenames_pred = sorted(glob.glob('./data_seg_res/mrcnn_skin_lr/*.jpg'))
# filenames_gt = sorted(glob.glob('./data/skinISBI2016/lr_resize256/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/skinISBI2016/lr_resize256/images/test/*.jpg'))
filenames_pred = sorted(glob.glob('/media/yuganlab/easystore1/projects collection/4adaptivesr/results/busi_hr_region_to_img/*.png'))
filenames_gt = sorted(glob.glob('../data/BUSI/hr_resize512/labels/test/*.png'))
filenames_im = sorted(glob.glob('../data/BUSI/hr_resize512/images/test/*.png'))

# #skin lr smallregion 128 yolo res
# f=128
# filenames_pred = sorted(glob.glob('./data_seg_res/yolo_res_skin_lr_region/*.png'))
# filenames_gt = sorted(glob.glob('./data/skinISBI2016/skin_yolo_res/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/skinISBI2016/skin_yolo_res/images/test/*.png'))

# #skin lr smallregion 128 yolo res to img
# f=128
# filenames_pred = sorted(glob.glob('./data_seg_res/yolo_res_skin_lr_region_to_img/*.png'))
# filenames_gt = sorted(glob.glob('./data/skinISBI2016/lr_resize256/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/skinISBI2016/lr_resize256/images/test/*.jpg'))

###########################busi
# #BUSI hr 512
# f = 256
# filenames_pred = sorted(glob.glob('./data_seg_res/busi_hr/*.png'))
# filenames_gt = sorted(glob.glob('./data/BUSI/hr_resize512/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/BUSI/hr_resize512/images/test/*.png'))

# #BUSI lr smallregion 128
# f=128
# filenames_pred = sorted(glob.glob('./data_seg_res/busi_lr_region/*.png'))
# filenames_gt = sorted(glob.glob('./data/BUSI/small_region_lr256/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/BUSI/small_region_lr256/images/test/*.png'))

# # #BUSI lr 256 maskrcnn
# f=256
# filenames_pred = sorted(glob.glob('./data_seg_res/mrcnn_busi_lr/*.png'))
# filenames_gt = sorted(glob.glob('./data/BUSI/lr_resize256/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/BUSI/lr_resize256/images/test/*.png'))

# #BUSI lr smallregion 128 yolo res
# f=128
# filenames_pred = sorted(glob.glob('./data_seg_res/yolo_res_busi_lr_region/*.png'))
# filenames_gt = sorted(glob.glob('./data/BUSI/busi_yolo_res/labels/test/*.png'))
# filenames_im = sorted(glob.glob('./data/BUSI/busi_yolo_res/images/test/*.png'))

for i in range(len(filenames_pred)):    
# for i in range(1):    

    imgA = cv2.imread(filenames_pred[i]) 
    imgB = cv2.imread(filenames_gt[i])  
    imgC = cv2.imread(filenames_im[i])
    imgC = cv2.cvtColor(imgC, cv2.COLOR_BGR2RGB)
    
    print(filenames_pred[i])
    print(filenames_gt[i])
    print(filenames_im[i])


#     imgA = imgA[:,:,0]
#     imgA = np.squeeze(imgA)
#     imgA = imgA /255

#     imgA = np.repeat(imgA[..., np.newaxis], 3, axis=2)
#     imgB = np.repeat(imgB[..., np.newaxis], 3, axis=2)
                                

    
    imgA = cv2.resize(imgA, (f, f), 
               interpolation = cv2.INTER_LINEAR)
    
    imgB = cv2.resize(imgB, (f, f), 
               interpolation = cv2.INTER_LINEAR)

#     re = np.concatenate((imgA,imgB,imgC),1)
#     plt.imshow(re)
#     plt.show()
    
    true_mask = imgB[:,:,0]/255
    pred_mask = imgA[:,:,0]/255
  
    dice = dice_coefficient(true_mask, pred_mask)
    dice_score.append(dice)
#     print('dice:',dice)
                                


    pa = pixel_accuracy1(true_mask, pred_mask)
    pa_score.append(pa)
    
    IoU = iou_score(true_mask, pred_mask)
    IoU_score.append(IoU)
  
#     sens,spec = sensitivity_specificity(true_mask, pred_mask)
#     sens_score.append(sens)
#     spec_score.append(spec)
    

#     true_mask = true_mask.astype(np.uint8)
#     pred_mask = pred_mask.astype(np.uint8)
    
#     if len(np.unique(pred_mask))>1 and np.sum(pred_mask)>1 and len(np.unique(true_mask))>1 and np.sum(true_mask)>1 :
# #         u = find_contours(true_mask)
# #         v = find_contours(pred_mask)
# #         avg_dist = average_hausdorff_distance(u, v)
#         avg_dist = average_hausdorff_distance(true_mask, pred_mask)
#         ahd_score.append(avg_dist)
    
#     kappa = calculate_kappa(true_mask, pred_mask)
#     kappa_score.append(kappa)

a = np.mean(dice_score)
a_std = np.std(dice_score)

b = np.mean(pa_score)
b_std = np.std(pa_score)

c = np.mean(IoU_score)
c_std = np.std(IoU_score)

# d = np.mean(sens_score)
# d_std = np.std(sens_score)

# e = np.mean(spec_score)
# e_std = np.std(spec_score)

# f = np.mean(ahd_score)
# f_std = np.std(ahd_score)

# g = np.mean(kappa_score)
# g_std = np.std(kappa_score)

print("Dice +/- std is {} +/- {}".format(a, a_std))
print("PA +/- std is {} +/- {}".format(b, b_std))
print("IoU +/- std is {} +/- {}".format(c, c_std))
# print("sensitivity +/- std is {} +/- {}".format(d, d_std))
# print("specificity +/- std is {} +/- {}".format(e, e_std))
# print("AHD +/- std is {} +/- {}".format(f, f_std))
# print("kappa +/- std is {} +/- {}".format(g, g_std))


# # YOLO res SR : put small region res back to full img

import numpy as np
import matplotlib.pyplot as plt
import cv2
from eval_seg_metrics import pixel_accuracy,dice_coef,mean_accuracy
import glob
from PIL import Image
import pathlib


#brain lr smallregion 128 yolo res
# label_path = './runs/detect/predict_brain/labels'
# images_path = "../data/brain_mri/downsample2x/images/test"
# masks_path = "../data/brain_mri/downsample2x/labels/test"
# pred_mask_path_sr = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/nospatial/brain/pred'
# pred_mask_path = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/nospatial/brain/pred'
# out_path_mask = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/nospatial/brain/backimg'

# # # #skin lr smallregion 128 yolo res
# label_path = './runs/detect/predict_skin/labels'
# images_path = "../data/skinISBI2016/lr_resize256/images/test"
# masks_path = "../data/skinISBI2016/lr_resize256/labels/test"
# pred_mask_path_sr = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/noECS/skin/pred'
# # pred_mask_path = './data_seg_res/yolo_res_skin_lr_region'
# pred_mask_path = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/noECS/skin/pred'
# out_path_mask = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/noECS/skin/backimg'

# #BUSI lr smallregion 128 yolo res
label_path = './runs/detect/predict_busi/labels'
images_path = "../data/BUSI/lr_resize256/images/test"
masks_path = "../data/BUSI/lr_resize256/labels/test"
pred_mask_path_sr = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/nospatial/BUSI/pred'
pred_mask_path = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/nospatial/BUSI/pred'
out_path_mask = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/Step6-segmentation/ablation/nospatial/BUSI/backimg'

##################hr seg model res
# # # #skin hr smallregion 256 yolo res
# label_path = './runs/detect/predict_skin/labels'
# images_path = "./data/skinISBI2016/hr_resize1024/images/test"
# masks_path = "./data/skinISBI2016/hr_resize1024/labels/test"
# pred_mask_path_sr = './data_seg_res/yolo_res_skin_hr_region_sr'
# pred_mask_path = './data_seg_res/yolo_res_skin_hr_region'
# out_path_mask = './data_seg_res/yolo_res_skin_hr_region_sr_to_img/'

# #brain hr smallregion 128 yolo res
# label_path = './runs/detect/predict_brain/labels'
# images_path = "./data/brain_mri/hr/images/test"
# masks_path = "./data/brain_mri/hr/labels/test"
# pred_mask_path_sr = './data_seg_res/yolo_res_brain_hr_region_sr/'
# pred_mask_path = './data_seg_res/yolo_res_brain_hr_region/'
# out_path_mask = './data_seg_res/yolo_res_brain_hr_region_sr_to_img/'

# ## busi hr smallregion 128 yolo res
# label_path = './runs/detect/predict_busi/labels'
# images_path = "./data/BUSI/hr_resize512/images/test"
# masks_path = "./data/BUSI/hr_resize512/labels/test"
# pred_mask_path_sr = './data_seg_res/yolo_res_busi_hr_region_sr/'
# pred_mask_path = './data_seg_res/yolo_res_busi_hr_region/'
# out_path_mask = './data_seg_res/yolo_res_busi_hr_region_sr_to_img/'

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
        pred_name = txtfile_name[:-4]+'_1.png'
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
toshow = np.concatenate((np.asarray(mask),pred_out),1)
plt.imshow(toshow)
plt.show()

# # YOLO res : put small region res back to full img

import numpy as np
import matplotlib.pyplot as plt
import cv2
from eval_seg_metrics import pixel_accuracy,dice_coef,mean_accuracy
import glob
from PIL import Image
import pathlib

######################yolo res
# #brain lr smallregion 128 yolo res
# label_path = './runs/detect/predict_brain/labels'
# images_path = "./data/brain_mri/downsample2x/images/test"
# masks_path = "./data/brain_mri/downsample2x/labels/test"
# pred_mask_path = './data_seg_res/yolo_res_brain_lr_region/'
# out_path_mask = './data_seg_res/yolo_res_brain_lr_region_to_img/'

# #skin lr smallregion 128 yolo res
label_path = './runs/detect/predict_skin/labels'
images_path = "./data/skinISBI2016/lr_resize256/images/test"
masks_path = "./data/skinISBI2016/lr_resize256/labels/test"
pred_mask_path = './data_seg_res/yolo_res_skin_lr_region/'
out_path_mask = './data_seg_res/yolo_res_skin_lr_region_to_img/'

# # #BUSI lr smallregion 128 yolo res
# label_path = './runs/detect/predict_busi/labels'
# images_path = "./data/BUSI/lr_resize256/images/test"
# masks_path = "./data/BUSI/lr_resize256/labels/test"
# pred_mask_path = './data_seg_res/yolo_res_busi_lr_region/'
# out_path_mask = './data_seg_res/yolo_res_busi_lr_region_to_img/'

###############################################lr region
# # #brain lr smallregion 128 
# label_path =  "./data/brain_mri/foryolo_downsample2x/valid/labels"
# images_path = "./data/brain_mri/downsample2x/images/test"
# masks_path = "./data/brain_mri/downsample2x/labels/test"
# pred_mask_path = './data_seg_res/brain_lr_small_region/'
# out_path_mask = './data_seg_res/brain_lr_region_to_img/'

# # #skin lr smallregion 128
# label_path = "./data/skinISBI2016/yolo_lr256/valid/labels"
# images_path = "./data/skinISBI2016/lr_resize256/images/test"
# masks_path = "./data/skinISBI2016/lr_resize256/labels/test"
# pred_mask_path = './data_seg_res/skin_lr_region_64/'
# out_path_mask = './data_seg_res/skin_lr_region_to_img_64/'


# # #BUSI lr smallregion 128 
# label_path = "./data/BUSI/yolo_lr256/valid/labels"
# images_path = "./data/BUSI/lr_resize256/images/test"
# masks_path = "./data/BUSI/lr_resize256/labels/test"
# pred_mask_path = './data_seg_res/busi_lr_region/'
# out_path_mask = './data_seg_res/busi_lr_region_to_img/'

###############################################hr region

# # #skin hr smallregion 256
# label_path = "./data/skinISBI2016/yolo_lr256/valid/labels"
# images_path = "./data/skinISBI2016/hr_resize1024/images/test"
# masks_path = "./data/skinISBI2016/hr_resize1024/labels/test"
# pred_mask_path = './data_seg_res/skin_hr_region/'
# out_path_mask = './data_seg_res/skin_hr_region_to_img/'

# # # #brain hr smallregion 128 
# label_path =  "./data/brain_mri/foryolo_downsample2x/valid/labels"
# images_path = "./data/brain_mri/hr/images/test"
# masks_path = "./data/brain_mri/hr/labels/test"
# pred_mask_path = './data_seg_res/brain_hr_small_region/'
# out_path_mask = './data_seg_res/brain_hr_region_to_img/'

# # #BUSI hr smallregion 256 
# label_path = "./data/BUSI/yolo_lr256/valid/labels"
# images_path = "./data/BUSI/hr_resize512/images/test"
# masks_path = "./data/BUSI/hr_resize512/labels/test"
# pred_mask_path = './data_seg_res/busi_hr_region/'
# out_path_mask = './data_seg_res/busi_hr_region_to_img/'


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
        pred_copy = pred[6:-6,6:-6]
        pred_copy = cv2.resize(pred_copy,(xmax-xmin,ymax-ymin))
        pred_out[ymin:ymax,xmin:xmax] = pred_copy
        
    pred_save_name = out_path_mask+'/'+img_basename[:-4]+'.png'
    cv2.imwrite(pred_save_name,pred_out)
    
    toshow = np.concatenate((np.asarray(mask),pred_out),1)
    plt.imshow(toshow)
    plt.show()

file_path

# # eval small region back to img

import numpy as np
import matplotlib.pyplot as plt
import cv2
from eval_seg_metrics import pixel_accuracy,dice_coef,mean_accuracy
import glob

dice_score = []
pa_score = []
IoU_score=[]
sens_score = []
spec_score = []
ahd_score = []
kappa_score=[]

#####################################yolo sr

# #skin lr smallregion 128 yolo res to img
# f=128
# images_path = "./data/skinISBI2016/lr_resize256/images/test"
# masks_path = "./data/skinISBI2016/lr_resize256/labels/test"
# preds_path = './data_seg_res/yolo_res_skin_lr_region_sr_to_img/'

# #busi lr smallregion 128 yolo res to img
# f=128
# images_path = "./data/BUSI/lr_resize256/images/test"
# masks_path = "./data/BUSI/lr_resize256/labels/test"
# preds_path = './data_seg_res/yolo_res_busi_lr_region_sr_to_img/'

# #brain lr smallregion 128 yolo res to img
# f=128
# images_path = "./data/brain_mri/downsample2x/images/test"
# masks_path = "./data/brain_mri/downsample2x/labels/test"
# preds_path = './data_seg_res/yolo_res_brain_lr_region_sr_to_img/'

# #skin hr smallregion 256 yolo res to img
# f=256
# images_path = "./data/skinISBI2016/hr_resize1024/images/test"
# masks_path = "./data/skinISBI2016/hr_resize1024/labels/test"
# preds_path = './data_seg_res/yolo_res_skin_hr_region_sr_to_img/'

# #brain lr smallregion 128 yolo res to img
# f=128
# images_path = "./data/brain_mri/hr/images/test"
# masks_path = "./data/brain_mri/hr/labels/test"
# preds_path = './data_seg_res/yolo_res_brain_hr_region_sr_to_img/'

# #busi lr smallregion 128 yolo res to img
# f=256
# images_path = "./data/BUSI/hr_resize512/images/test"
# masks_path = "./data/BUSI/hr_resize512/labels/test"
# preds_path = './data_seg_res/yolo_res_busi_hr_region_sr_to_img/'

####################################yolo
# #skin lr smallregion 128 yolo res to img
f=128
images_path = "./data/skinISBI2016/lr_resize256/images/test"
masks_path = "./data/skinISBI2016/lr_resize256/labels/test"
preds_path = './data_seg_res/yolo_res_skin_lr_region_to_img/'

# #busi lr smallregion 128 yolo res to img
# f=128
# images_path = "./data/BUSI/lr_resize256/images/test"
# masks_path = "./data/BUSI/lr_resize256/labels/test"
# preds_path = './data_seg_res/yolo_res_busi_lr_region_to_img/'

# #skin lr smallregion 128 yolo res to img
# f=128
# images_path = "./data/brain_mri/downsample2x/images/test"
# masks_path = "./data/brain_mri/downsample2x/labels/test"
# preds_path = './data_seg_res/yolo_res_brain_lr_region_to_img/'


#####################################small region
#skin lr smallregion 128 to img
# f=64
# images_path = "./data/skinISBI2016/lr_resize256/images/test"
# masks_path = "./data/skinISBI2016/lr_resize256/labels/test"
# preds_path = './data_seg_res/skin_lr_region_to_img_64/'

# #skin hr smallregion 256 to img
# f=1024
# images_path = "./data/skinISBI2016/hr_resize1024/images/test"
# masks_path = "./data/skinISBI2016/hr_resize1024/labels/test"
# preds_path = './data_seg_res/skin_hr_region_to_img/'

# #busi lr smallregion 128 to img
# f=128
# images_path = "./data/BUSI/lr_resize256/images/test"
# masks_path = "./data/BUSI/lr_resize256/labels/test"
# preds_path = './data_seg_res/busi_lr_region_to_img/'

# #brain lr smallregion 128 to img
# f=128
# images_path = "./data/brain_mri/downsample2x/images/test"
# masks_path = "./data/brain_mri/downsample2x/labels/test"
# preds_path = './data_seg_res/brain_lr_region_to_img/'

# #brain hr smallregion 128 to img
# f=128
# images_path = "./data/brain_mri/hr/images/test"
# masks_path = "./data/brain_mri/hr/labels/test"
# preds_path = './data_seg_res/brain_hr_region_to_img/'

# #busi hr smallregion 256 to img
# f=256
# images_path = "./data/BUSI/hr_resize512/images/test"
# masks_path = "./data/BUSI/hr_resize512/labels/test"
# preds_path = './data_seg_res/busi_hr_region_to_img/'

all_images = sorted(os.listdir(images_path))  
all_masks = sorted(os.listdir(masks_path))  
all_preds = sorted(os.listdir(preds_path))  


for ind,file_name in enumerate(all_preds):
    pred_path = preds_path+'/'+file_name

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
    img_basename = os.path.basename(img_path)    

#     m,n = image.size

    imgA = cv2.imread(pred_path) 
    imgB = cv2.imread(mask_path)  
    imgC = cv2.imread(img_path)
    imgC = cv2.cvtColor(imgC, cv2.COLOR_BGR2RGB)
    

#     imgA = imgA[:,:,0]
#     imgA = np.squeeze(imgA)
#     imgA = imgA /255

#     imgA = np.repeat(imgA[..., np.newaxis], 3, axis=2)
#     imgB = np.repeat(imgB[..., np.newaxis], 3, axis=2)
                                

    
    imgA = cv2.resize(imgA, (f, f), 
               interpolation = cv2.INTER_LINEAR)
    
    imgB = cv2.resize(imgB, (f, f), 
               interpolation = cv2.INTER_LINEAR)
    
    imgC = cv2.resize(imgC, (f, f), 
               interpolation = cv2.INTER_LINEAR)
    
    re = np.concatenate((imgA,imgB,imgC),1)
    plt.imshow(re)
    plt.show()
    
    true_mask = imgB[:,:,0]/255
    pred_mask = imgA[:,:,0]/255
  
    dice = dice_coefficient(true_mask, pred_mask)
    dice_score.append(dice)
                                
    pa = pixel_accuracy1(true_mask, pred_mask)
    pa_score.append(pa)
    
    IoU = iou_score(true_mask, pred_mask)
    IoU_score.append(IoU)
  
    sens,spec = sensitivity_specificity(true_mask, pred_mask)
    sens_score.append(sens)
    spec_score.append(spec)
    

    true_mask = true_mask.astype(np.uint8)
    pred_mask = pred_mask.astype(np.uint8)
    
    if len(np.unique(pred_mask))>1 and np.sum(pred_mask)>1 and len(np.unique(true_mask))>1 and np.sum(true_mask)>1 :
#         u = find_contours(true_mask)
#         v = find_contours(pred_mask)
#         avg_dist = average_hausdorff_distance(u, v)
        avg_dist = average_hausdorff_distance(true_mask, pred_mask)
        ahd_score.append(avg_dist)
    
    kappa = calculate_kappa(true_mask, pred_mask)
    kappa_score.append(kappa)

a = np.mean(dice_score)
a_std = np.std(dice_score)

b = np.mean(pa_score)
b_std = np.std(pa_score)

c = np.mean(IoU_score)
c_std = np.std(IoU_score)

d = np.mean(sens_score)
d_std = np.std(sens_score)

e = np.mean(spec_score)
e_std = np.std(spec_score)

f = np.mean(ahd_score)
f_std = np.std(ahd_score)

g = np.mean(kappa_score)
g_std = np.std(kappa_score)

print("Dice +/- std is {} +/- {}".format(a, a_std))
print("PA +/- std is {} +/- {}".format(b, b_std))
print("IoU +/- std is {} +/- {}".format(c, c_std))
print("sensitivity +/- std is {} +/- {}".format(d, d_std))
print("specificity +/- std is {} +/- {}".format(e, e_std))
print("AHD +/- std is {} +/- {}".format(f, f_std))
print("kappa +/- std is {} +/- {}".format(g, g_std))


len(kappa_score)

yolo res region to full img
skin
Dice +/- std is 0.9119181741060219 +/- 0.08456464466998004
PA +/- std is 0.9463876761642157 +/- 0.05339766676128272
IoU +/- std is 0.8514514921250087 +/- 0.11367937891094881
sensitivity +/- std is 0.9381761341993259 +/- 0.10864874900587158
specificity +/- std is 0.9693673352582901 +/- 0.07348212012564509
AHD +/- std is 3.8907253256089187 +/- 3.6963942125350315
kappa +/- std is 0.8683634271986627 +/- 0.11931099109717605
busi
Dice +/- std is 0.8152070323589946 +/- 0.23351544325395646
PA +/- std is 0.9636558532714844 +/- 0.049383330441929586
IoU +/- std is 0.7461735669786232 +/- 0.23899929520010935
sensitivity +/- std is 0.8577072913756616 +/- 0.23960263297764228
specificity +/- std is 0.9857486808424941 +/- 0.0363356375716662
AHD +/- std is 5.149245817409996 +/- 7.407016526763924
kappa +/- std is 0.7989921225485543 +/- 0.2486210154864611
brain
Dice +/- std is 0.8318230172058814 +/- 0.12191543457219815
PA +/- std is 0.9910800667696221 +/- 0.007747269740806939
IoU +/- std is 0.7315342652331043 +/- 0.1506989226955401
sensitivity +/- std is 0.8719500503518287 +/- 0.13056984168380759
specificity +/- std is 0.9963940550837959 +/- 0.005273525089764204
AHD +/- std is 1.897870786444943 +/- 1.2853483939442576
kappa +/- std is 0.823379147940454 +/- 0.12766742142281914

lr region to full img 
brain 
Dice +/- std is 0.8170658265039358 +/- 0.11533043424352166
PA +/- std is 0.9932621708622685 +/- 0.0053781205078810386
IoU +/- std is 0.7084649581541252 +/- 0.1510753863564036
sensitivity +/- std is 0.8293666990586603 +/- 0.144206745521495
specificity +/- std is 0.9973656411117312 +/- 0.0028372756166350393
AHD +/- std is 1.6371471831608675 +/- 0.5655949423549183
kappa +/- std is 0.8111240503496915 +/- 0.118345062529485

skin
Dice +/- std is 0.9459310642530936 +/- 0.028242147426625785
PA +/- std is 0.9626274108886719 +/- 0.029480861320920246
IoU +/- std is 0.905185254801806 +/- 0.04809227331233245
sensitivity +/- std is 0.958242457169361 +/- 0.04866522170646275
specificity +/- std is 0.9848717350238761 +/- 0.04487110484823098
AHD +/- std is 2.792698201940138 +/- 2.158201948562567
kappa +/- std is 0.9153597774022262 +/- 0.06490943816660528

busi
Dice +/- std is 0.8993903978927722 +/- 0.057899860699772654
PA +/- std is 0.9783463388119104 +/- 0.0201880646525515
IoU +/- std is 0.8372203154713725 +/- 0.08940128017187779
sensitivity +/- std is 0.9303476353820667 +/- 0.07424113303522051
specificity +/- std is 0.9943038222415548 +/- 0.009975151260193039
AHD +/- std is 2.347832389025086 +/- 1.1725799786043025
kappa +/- std is 0.8891611126169672 +/- 0.06650613118232789
