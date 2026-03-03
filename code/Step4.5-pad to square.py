# Converted from Step4.5-pad to square.ipynb

from PIL import Image, ImageOps
import os
import imageio
import glob
import numpy as np
import cv2
import matplotlib.pyplot as plt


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


if __name__ == "__main__":
    cwd = os.getcwd()
    
    path = '../data/skinISBI2016/skin_yolo_res/images/test/*'
    out_dir = '../data/skinISBI2016/skin_yolo_res/images/test_square_pad/'
    from pathlib import Path
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    img_list = sorted(glob.glob(path))
    print(len(img_list))

    
    for i in range(len(img_list)):

        file_name = os.path.basename(img_list[i])
        
        out_path = out_dir+file_name
        
    
        img = Image.open(img_list[i]).convert('RGB')
#         img = img.convert('RGB')
        sizew,sizeh = img.size
        sizeout = np.max((sizew,sizeh))
        plt.imshow(img)
        plt.show()
        img = resize_with_padding(img, (sizeout, sizeout))
        plt.imshow(img)
        plt.show()
        # img.save(out_path)

#         img = np.array(img)
#         plt.imshow(img)
#         plt.show()
#         cv2.imwrite(out_path,img)
    

if __name__ == "__main__":
    cwd = os.getcwd()
    
    category = 'train'
    category2 = 'images'
    sizewh = 640
    
    path = cwd+'/segdata/busi_downsample4x/'+category+'_'+category2+'/'+'*.png'
    path = 'segdata/busi_downsample4x_object/valid_masks_detect_res_v3/*.png'
    
    path =  "metasr/OCTFullDataCross1Train/LR_bicubic/noiseX1.00srX4.00/*.png"
#     print(path)

    img_list = sorted(glob.glob(path))
#     print(img_list)

#     out_base_path = 'segdata/busi_downsample4x_fullimage/'+category+'_'+category2+'_pad/'
    out_base_path = 'segdata/busi_downsample4x_object/valid_masks_detect_res_pad_v3/'
    out_base_path =  "metasr/OCTFullDataCross1Train/LR_bicubic/noiseX1.00srX4.00/"
    
    if not os.path.exists(out_base_path):
        os.mkdir(out_base_path)
    
    size_list = []
    for i in range(len(img_list)):
#         print(img_list[i])

        file_name = os.path.basename(img_list[i])

        
        out_path = out_base_path+file_name
        
        
        if not os.path.exists(out_base_path):
            os.mkdir(out_base_path)
#         print(out_path)
#     for j in range(len(filenames_im)):
        
        if category2=='images'or category2=='masks':
            img = Image.open(img_list[i])
            img=img.convert('L') 
#             img = np.array(img)
#             print(np.unique(img))
            
            sizew,sizeh = img.size

            print(img.size)
            
            max_line = max(sizew,sizeh)
            size_list.append(max_line)
            
            img = resize_with_padding(img, (max_line, max_line))
            
            print(img.size)

    #         img.show()
            img= np.array(img)
            img =img.reshape(img.shape + (1,))
            print(img.shape)
            img = np.asarray(img)
#             img.save(out_path)
            cv2.imwrite(out_path,img)
        else:
            img = Image.open(name)        
    #         print(img)
            img = resize_with_padding(img, (sizewh, sizewh))
            img = np.asarray(img) / 255
#             img = np.array(img/img.max(),dtype=np.uint8)
#             img.save(out_path)
            cv2.imwrite(out_path,img)
    
# print(size_list.mean)
print(sum(size_list) / len(size_list))

if __name__ == "__main__":
    cwd = os.getcwd()
    
    category = 'train'
    category2 = 'images'
    sizewh = int(600/2)
    
#     path = cwd+'/Pytorch-UNet/outputs/smallregion_downsample4x_'+category+'_'+category2+'/'+'*.png'
#     path = cwd+'/segdata/busi_downsample4x/'+category+'_'+category2+'/'+'*.png'
#     path = cwd+'/segdata/busi_downsample4x_object/'+category+'_'+category2+'/'+'*.png'
#     path = 'segdata/busi_downsample4x_object/valid_masks_detect_res_v3/*.png'
    
    path =  "metasr/OCTFullDataCross1Train/LR_bicubic/noiseX1.00srX2.00/*.png"
#     path =  "metasr/OCTFullDataCross1Train/HR/*.png"
    #     path = cwd+'/datasets/busi_hr/train/images/'+'*.jpg'
#     print(path)

    img_list = sorted(glob.glob(path))
#     print(img_list)

#     out_base_path = 'segdata/busi_downsample4x_fullimage/'+category+'_'+category2+'_pad/'
#     out_base_path = 'segdata/busi_downsample4x_object/valid_masks_detect_res_pad_v3/'
    out_base_path =  "metasr/OCTFullDataCross1Train/LR_bicubic/noiseX1.00srX4.00/"
    
    if not os.path.exists(out_base_path):
        os.mkdir(out_base_path)
    
    size_list = []
    for i in range(len(img_list)):
#         print(img_list[i])

        file_name = os.path.basename(img_list[i])

        
        out_path = out_base_path+file_name
        
        
        if not os.path.exists(out_base_path):
            os.mkdir(out_base_path)
#         print(out_path)
#     for j in range(len(filenames_im)):
        
        if category2=='images'or category2=='masks':
            img = Image.open(img_list[i])
            img=img.convert('L') 
#             img = np.array(img)
#             print(np.unique(img))
            
            sizew,sizeh = img.size
#             if sizew<=512:
#                 sizew = 512
#             if sizeh<=512:
#                 sizeh =512
                
#             print(img.size)

#             max_line = max(sizew,sizeh)
#             size_list.append(max_line)
            img = img.resize((sizewh,sizewh))
#             img = resize_with_padding(img, (sizew, sizeh))

            print(img.size)

    #         img.show()
            img= np.array(img)
            img =img.reshape(img.shape + (1,))
            print(img.shape)
            img = np.asarray(img)
#             img.save(out_path)
            cv2.imwrite(out_path,img)
        else:
            img = Image.open(name)        
    #         print(img)
            img = resize_with_padding(img, (sizewh, sizewh))
            img = np.asarray(img) / 255
#             img = np.array(img/img.max(),dtype=np.uint8)
#             img.save(out_path)
            cv2.imwrite(out_path,img)
    
# print(size_list.mean)
print(sum(size_list) / len(size_list))

rm -r segdata/busi_downsample4x/train_images_padding

rm -r segdata/busi_downsample4x/train_masks_padding

rm -r segdata/busi_downsample4xvalid_images_padding

rm -r segdata/busi_downsample4x/valid_masks_padding

rm -r Pytorch-UNet/outputs/smallregion_sr_128patches/train_images_seg_result

\smallregion_downsample4x_64patches\train_images

rm -r Pytorch-UNet/checkpoints_hr_128patches

rm -r Pytorch-UNet/checkpoints_hr_pad_fullimage_256

rm -r segdata/busi_downsample4x_object

rm -r segdata/busi_hr_object/valid_masks_detect_res

os.getcwd()

import os
import shutil

# Providing the folder path
origin = 'Pytorch-UNet/outputs/smallregion_sr_128patches/train_images/'
target = 'Pytorch-UNet/outputs/smallregion_sr_128patches/train_images_seg_result/'

if not os.path.exists(target):
    os.mkdir(target)

# Fetching the list of all the files
files = os.listdir(origin)

# Fetching all the files to directory
for file_name in files:
    shutil.copy(origin+file_name, target+file_name)
print("Files are copied successfully")

import os
import shutil

# Providing the folder path
origin = 'Pytorch-UNet/outputs/smallregion_downsample4x_64patches/train_images/'
target = 'Pytorch-UNet/outputs/smallregion_downsample4x_64patches/train_images_seg_result/'

if not os.path.exists(target):
    os.mkdir(target)

# Fetching the list of all the files
files = os.listdir(origin)

# Fetching all the files to directory
for file_name in files:
    shutil.copy(origin+file_name, target+file_name)
print("Files are copied successfully")
