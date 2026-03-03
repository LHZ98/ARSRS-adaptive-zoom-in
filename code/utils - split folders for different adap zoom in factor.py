# Converted from utils - split folders for different adap zoom in factor.ipynb

from PIL import Image, ImageOps
import os
import imageio
import glob
import numpy as np
import cv2

def get_info(filenames, ext, root):
    images = []
    for filename in filenames :
        filepath = os.path.join(root,filename)
        if ext == '.npy':
            image = np.load(filepath)
        elif ext == '.JPG' or ext == '.tif' or ext =='.png':
            image = imageio.imread(filepath)
        images.append(image)
    return images

def get_data(directory,ext):
    from os import listdir
    from os.path import isfile, join
    
    root_path = ""
    filenames = [f for f in listdir(directory) if isfile(join(directory, f)) and f != '.DS_Store']
    filenames = sorted(filenames)
    return filenames, get_info(filenames, ext, directory)

def padding(img, expected_size):
    desired_size = expected_size
    delta_width = desired_size - img.size[0]
    delta_height = desired_size - img.size[1]
    pad_width = delta_width // 2
    pad_height = delta_height // 2
    padding = (pad_width, pad_height, delta_width - pad_width, delta_height - pad_height)
    return ImageOps.expand(img, padding)


def resize_with_padding(img, expected_size):
    img.thumbnail((expected_size[0], expected_size[1]))
    # print(img.size)
    delta_width = expected_size[0] - img.size[0]
    delta_height = expected_size[1] - img.size[1]
    pad_width = delta_width // 2
    pad_height = delta_height // 2
    padding = (pad_width, pad_height, delta_width - pad_width, delta_height - pad_height)
    return ImageOps.expand(img, padding)


# # move resized to square imgs

path = '../data/skinISBI2016/skin_yolo_res/images/test_square/*'
denominator = 512

# path = './data/brain_mri/brain_yolo_res/images/test_square/*'
# denominator = 128

# path = './data/BUSI/busi_yolo_res/images/test_square/*'
# denominator = 256

from pathlib import Path

img_list = sorted(glob.glob(path))
# denominator = 128

for i in range(len(img_list)):
#     print(img_list[i])
    file_name = os.path.basename(img_list[i])
    
    
    img = Image.open(img_list[i])
#     img=img.convert('L') 
    sizew,sizeh = img.size
#     n = str(np.rint(denominator/sizew).astype(int))
    n = np.around(denominator/sizew,decimals = 2)
    n = str(format(n, '.2f'))
#     out_base_path = '/media/yuganlab/easystore1/project3/thesis/data/data4to1/small_regions_downsample4x_YOLO_detection_result_pad/masks_to_zoomin/srX'+n +'/'
    out_base_path = './metasr/SkinYoloRes/LR_bicubic/noiseX1.00srX'+n+'/'
    Path(out_base_path).mkdir(parents=True, exist_ok=True)
# noiseX1.00srX4.00
    out_path = out_base_path+file_name
    print(out_path)

    if not os.path.exists(out_base_path):
        os.mkdir(out_base_path)


    img= np.array(img)
#     img =img.reshape(img.shape + (1,))
    print(img.shape)
    img = np.asarray(img)
    
#     cv2.imwrite(out_path,cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

# # move lr images

# path = './data/skinISBI2016/skin_yolo_res/images/test_square/*'
# path_pad = './data/skinISBI2016/lr_resize256/images/test/images/*'
# denominator = 256

# # path = './data/brain_mri/brain_yolo_res/images/test_square/*'
# # denominator = 128

# # path = './data/BUSI/busi_yolo_res/images/test_square/*'
# # denominator = 256

# from pathlib import Path

# img_list = sorted(glob.glob(path))
# img_pad_list = sorted(glob.glob(path_pad))

# for i in range(len(img_list)):
# #     print(img_list[i])
#     file_name = os.path.basename(img_list[i])
    
    
#     img = Image.open(img_list[i])
#     img_pad = Image.open(img_pad_list[i])

#     #     img=img.convert('L') 
#     sizew,sizeh = img.size
# #     n = str(np.rint(denominator/sizew).astype(int))
#     n = np.around(denominator/sizew,decimals = 2)
#     n = str(format(n, '.2f'))
# #     out_base_path = '/media/yuganlab/easystore1/project3/thesis/data/data4to1/small_regions_downsample4x_YOLO_detection_result_pad/masks_to_zoomin/srX'+n +'/'
#     out_base_path = './metasr/SkinYoloResPad/LR_bicubic/noiseX1.00srX'+n+'/'
#     Path(out_base_path).mkdir(parents=True, exist_ok=True)

#     out_path = out_base_path+file_name
#     print(out_path)


#     img= np.array(img_pad)
# #     img =img.reshape(img.shape + (1,))
#     print(img.shape)
#     img = np.asarray(img)
    
#     cv2.imwrite(out_path,cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

lr_filepath = './metasr/SkinYoloRes/LR_bicubic/noiseX1.00srX1.15'
glob.glob(os.path.join(lr_filepath, '*' + '.png'))

r=2.666
r = np.around(r,decimals = 2)
str(format(r, '.2f'))

# # generate script for sr

directory = './metasr/SkinYoloRes/LR_bicubic/'
dirs = sorted([x[0] for x in os.walk(directory)])

dirs[-1]

for i in range(1,len(dirs)):
    scale_factor = dirs[i][-4:]
    command = "python main.py --model metarcan --save metarcan_yolo_skin_test --save_results --data_test SkinYoloRes --pre_train ./experiment/metarcan_skin/model/model_800.pt --scale '1' --scale2 '"+ scale_factor +"' --test_only --n_GPUs 1 --n_color 3 --patch_size 4" 
    print(command)

# # mask zoomin

path = "/media/yuganlab/easystore1/project3/thesis/data/data4to1/small_regions_downsample4x_YOLO_detection_result_pad/masks/*"

img_list = sorted(glob.glob(path))
denominator = 512

for i in range(len(img_list)):
#     print(img_list[i])
    file_name = os.path.basename(img_list[i])
    
    
    img = Image.open(img_list[i])
    img=img.convert('L') 
    sizew,sizeh = img.size
    scale = np.rint(denominator/sizew).astype(int)
    n = str(np.rint(denominator/sizew).astype(int))
    
    
    out_base_path = '/media/yuganlab/easystore1/project3/thesis/data/data4to1/small_regions_downsample4x_YOLO_detection_result_pad/masks_to_zoomin/'
#     out_base_path = '/media/yuganlab/easystore1/project3/thesis/data/data4to1/small_regions_downsample4x_YOLO_detection_result_pad/noiseX1.00srX'+n +'.00/'
# noiseX1.00srX4.00
    out_path = out_base_path+file_name
    print(out_path)

    if not os.path.exists(out_base_path):
        os.mkdir(out_base_path)


    img= np.array(img)
    img =img.reshape(img.shape + (1,))
    print(img.shape)
    img = np.asarray(img)
    
    img = cv2.resize(img, dsize=(int(sizew*scale), int(sizeh*scale) ), interpolation=cv2.INTER_CUBIC)

    cv2.imwrite(out_path,img)

str(np.rint(1024/214).astype(int))
