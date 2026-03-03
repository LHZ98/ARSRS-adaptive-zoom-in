# Converted from Step1-downsample images and masks OCT.ipynb

# Import cv2, matplotlib, numpy
import cv2
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

def downsample_gray(all_imgs,out_path_img,f):
    
    for ind,img_name in enumerate(all_imgs):
        
        # Read the original image and know its type
        img1 = cv2.imread(img_name, 0)

        # Obtain the size of the original image
        [m, n] = img1.shape
#         print(img1.shape)

        img2 = np.zeros((m//f, n//f), dtype=np.int)


        for i in range(0, m, f):
            for j in range(0, n, f):
                try:

                    img2[i//f][j//f] = img1[i][j]
                except IndexError:
                    pass



        full_fname = os.path.basename(img_name)
        img_path = out_path_img+'/'+full_fname
#         cv2.imwrite(img_path, img2)

def downsample_rgb(all_imgs,out_path_img,f):
    
    for ind,img_name in enumerate(all_imgs):
        
        # Read the original image and know its type
        img1 = cv2.imread(img_name)

        # Obtain the size of the original image
        [m, n, c] = img1.shape

        img2 = np.zeros((m//f, n//f, c), dtype=np.int)

        for k in range(c):
            for i in range(0, m, f):
                for j in range(0, n, f):
                    try:

                        img2[i//f][j//f][k] = img1[i][j][k]
                    except IndexError:
                        pass



        full_fname = os.path.basename(img_name)
        img_path = out_path_img+'/'+full_fname
#         cv2.imwrite(img_path, img2)

def read_and_downsample_images(folder,out_folder,f):
#     imgs_path = folder+'/'+'*.jpg'
    mask_path = folder+'/'+'*.jpg'


#     all_imgs  = [f for f in glob.glob(imgs_path)]
    all_masks  = [f for f in glob.glob(mask_path)]

#     print(len(all_imgs))
#     print(len(all_masks))

#     all_imgs = sorted(all_imgs)
    all_masks = sorted(all_masks)

#     downsample_rgb(all_imgs,out_folder,f)
    downsample_gray(all_masks,out_folder,f)



# # root_dir = "datasets/brainmri"
# source_dir = '../data/brain_mri/small_region_hr/images/train'
# out_dir = "./meta/BrainCross2Train/LR_bicubic/noiseX1.00srX2.00"

source_dir = '../data/BUSI/hr'
out_dir = "../data/BUSI/downsample2x"

from pathlib import Path
Path(out_dir).mkdir(parents=True, exist_ok=True)

# subfolders = [ f.path for f in os.scandir(root_dir) if f.is_dir() ]
subfolders = [ 'images','labels']
subsubfolders = ['train', 'test']

f=2

for sub_folder in subfolders:
    folder_fname = sub_folder
    middle_folder_name = out_dir+'/'+folder_fname
    isExist = os.path.exists(middle_folder_name)
    if not isExist:
        os.mkdir(middle_folder_name)
    for sub_sub_folder in subsubfolders:      
        out_folder_name = middle_folder_name +'/'+sub_sub_folder
        isExist = os.path.exists(out_folder_name)
        if not isExist:
            os.mkdir(out_folder_name)
        source_folder = source_dir+'/'+sub_folder+'/'+sub_sub_folder
        print(source_folder)
        print(out_folder_name)
        read_and_downsample_images(source_folder,out_folder_name,f)

# # to metasr data folder

def downsample_rgb(all_imgs,out_path_img,f):
    
    for ind,img_name in enumerate(all_imgs):
        
        # Read the original image and know its type
        img1 = cv2.imread(img_name)

        # Obtain the size of the original image
        [m, n, c] = img1.shape

        img2 = np.zeros((m//f, n//f, c), dtype=np.int)

        for k in range(c):
            for i in range(0, m, f):
                for j in range(0, n, f):
                    try:

                        img2[i//f][j//f][k] = img1[i][j][k]
                    except IndexError:
                        pass



        full_fname = os.path.basename(img_name)
        img_path = out_path_img+'/'+full_fname
        cv2.imwrite(img_path, img2)
        
def read_and_downsample_images(folder,out_folder,f):
    imgs_path = folder+'/'+'*.jpg'
#     mask_path = folder+'/'+'*.jpg'


    all_imgs  = [f for f in glob.glob(imgs_path)]
#     all_masks  = [f for f in glob.glob(mask_path)]

#     print(len(all_imgs))
#     print(len(all_masks))

    all_imgs = sorted(all_imgs)
#     all_masks = sorted(all_masks)

    downsample_rgb(all_imgs,out_folder,f)
#     downsample_gray(all_masks,out_folder,f)

source_dir = './data/skinISBI2016/small_region_hr1024/images/train'
# out_dir = "./metasr/SkinCross2Train/HR"
out_dir = "./metasr/SkinCross2Train/LR_bicubic/noiseX1.00srX4.00"
f=4

from pathlib import Path
Path(out_dir).mkdir(parents=True, exist_ok=True)


read_and_downsample_images(source_dir,out_dir,f)

out_folder_name

# # resize

def resize_gray(all_imgs,out_path_img,f):
    
    for ind,img_name in enumerate(all_imgs):
        
        # Read the original image and know its type
        if img_name.endswith('png'):
            img1 = cv2.imread(img_name,0)
        else:
            img1 = cv2.imread(img_name)
        img1_resize = cv2.resize(img1, (f, f), 
               interpolation = cv2.INTER_NEAREST)
        # Obtain the size of the original image
#         [m, n, c] = img1.shape

#         img2 = np.zeros((m//f, n//f, c), dtype=np.int)

#         for k in range(c):
#             for i in range(0, m, f):
#                 for j in range(0, n, f):
#                     try:

#                         img2[i//f][j//f][k] = img1[i][j][k]
#                     except IndexError:
#                         pass



        full_fname = os.path.basename(img_name)
        img_path = out_path_img+'/'+full_fname
        cv2.imwrite(img_path, img1_resize)

def read_and_resize_images(folder,out_folder,f):
    imgs_path = folder+'/'+'*.jpg'
    imgs_path2 = folder +'/'+'*.png'
#     mask_path = mask_folder+'/'+'*.png'


    all_imgs  = [f for f in glob.glob(imgs_path)]
    all_imgs2  = [f for f in glob.glob(imgs_path2)]
    
    all_img=all_imgs.extend(all_imgs2)
#     all_masks  = [f for f in glob.glob(mask_path)]

#     print(len(all_imgs))
#     print(len(all_masks))

    all_imgs = sorted(all_imgs)
#     all_masks = sorted(all_masks)

    resize_gray(all_imgs,out_folder,f)
#     resize_gray(all_masks,out_folder_mask,f)


# root_dir = "datasets/brainmri"
source_dir = './data/BUSI/hr_512'
out_dir = "./data/BUSI/hr_resize512"

# source_dir = './data/skinISBI2016/hr_resize1024'
# out_dir = "./data/skinISBI2016/lr_resize256"

from pathlib import Path
Path(out_dir).mkdir(parents=True, exist_ok=True)

# subfolders = [ f.path for f in os.scandir(root_dir) if f.is_dir() ]
subfolders = [ 'labels','images']
subsubfolders = ['train', 'test']

f=512

for sub_folder in subfolders:
    folder_fname = sub_folder
    middle_folder_name = out_dir+'/'+folder_fname
    isExist = os.path.exists(middle_folder_name)
    if not isExist:
        os.mkdir(middle_folder_name)
    for sub_sub_folder in subsubfolders:      
        out_folder_name = middle_folder_name +'/'+sub_sub_folder
        isExist = os.path.exists(out_folder_name)
        if not isExist:
            os.mkdir(out_folder_name)
        source_folder = source_dir+'/'+sub_folder+'/'+sub_sub_folder
        print(source_folder)
        print(out_folder_name)
        read_and_resize_images(source_folder,out_folder_name,f)

# # downsample for metasr dataset

def resize_gray(all_imgs,out_path_img,f):
    
    for ind,img_name in enumerate(all_imgs):
        
        # Read the original image and know its type
        if img_name.endswith('png'):
            img1 = cv2.imread(img_name)
        else:
            img1 = cv2.imread(img_name)
        img1_resize = cv2.resize(img1, (f, f), 
               interpolation = cv2.INTER_NEAREST)
        # Obtain the size of the original image
#         [m, n, c] = img1.shape

#         img2 = np.zeros((m//f, n//f, c), dtype=np.int)

#         for k in range(c):
#             for i in range(0, m, f):
#                 for j in range(0, n, f):
#                     try:

#                         img2[i//f][j//f][k] = img1[i][j][k]
#                     except IndexError:
#                         pass



        full_fname = os.path.basename(img_name)
        img_path = out_path_img+'/'+full_fname
        cv2.imwrite(img_path, img1_resize)
        
def read_and_resize_images(folder,out_folder,f):
    imgs_path = folder+'/'+'*.jpg'
    imgs_path2 = folder +'/'+'*.png'
#     mask_path = mask_folder+'/'+'*.png'


    all_imgs  = [f for f in glob.glob(imgs_path)]
    all_imgs2  = [f for f in glob.glob(imgs_path2)]
    
    all_img=all_imgs.extend(all_imgs2)
#     all_masks  = [f for f in glob.glob(mask_path)]

#     print(len(all_imgs))
#     print(len(all_masks))

    all_imgs = sorted(all_imgs)
#     all_masks = sorted(all_masks)

    resize_gray(all_imgs,out_folder,f)
#     resize_gray(all_masks,out_folder_mask,f)

# root_dir = "datasets/brainmri"
# source_dir = './data/skinISBI2016/hr_resize1024'
# out_dir = "./metasr/SkinCross1Train/LR_bicubic/noiseX1.00srX3.00"
# f=1024//3

# source_dir = './data/brain_mri/hr_resize1024'
# out_dir = "./data/skinISBI2016/lr_resize256"

# source_dir = './data/brain_mri/hr'
# # out_dir = "./metasr/BrainCross1Test/HR"
# out_dir = "./metasr/BrainCross1Test/LR_bicubic/noiseX1.00srX2.00"
# f=int(256//2)

source_dir = './data/BUSI/hr_resize512'
# out_dir = "./metasr/BUSICross1Train/HR"
out_dir = "./metasr/BUSICross1Train/LR_bicubic/noiseX1.00srX4.00"
f=int(512//4)

from pathlib import Path
Path(out_dir).mkdir(parents=True, exist_ok=True)

# subfolders = [ f.path for f in os.scandir(root_dir) if f.is_dir() ]
subfolders = ['images']
subsubfolders = ['train']



for sub_folder in subfolders:
    folder_fname = sub_folder
    middle_folder_name = out_dir+'/'+folder_fname
    for sub_sub_folder in subsubfolders:      
#         out_folder_name = middle_folder_name +'/'+sub_sub_folder
#         Path(out_folder_name).mkdir(parents=True, exist_ok=True)

        source_folder = source_dir+'/'+sub_folder+'/'+sub_sub_folder
        print(source_folder)
        print(out_dir)
        read_and_resize_images(source_folder,out_dir,f)

int(256//2)

# # resize to square

def resize_gray(all_imgs,out_path_img):
    
    for ind,img_name in enumerate(all_imgs):
        
        # Read the original image and know its type
        if img_name.endswith('png'):
            img1 = cv2.imread(img_name)
        else:
            img1 = cv2.imread(img_name)
            
        [m, n, c] = img1.shape
        f = m if m>n else n
        
        img1_resize = cv2.resize(img1, (f, f), 
               interpolation = cv2.INTER_NEAREST)
        # Obtain the size of the original image
#         [m, n, c] = img1.shape

#         img2 = np.zeros((m//f, n//f, c), dtype=np.int)

#         for k in range(c):
#             for i in range(0, m, f):
#                 for j in range(0, n, f):
#                     try:

#                         img2[i//f][j//f][k] = img1[i][j][k]
#                     except IndexError:
#                         pass



        full_fname = os.path.basename(img_name)
        img_path = out_path_img+'/'+full_fname
        cv2.imwrite(img_path, img1_resize)

def read_and_resize_images(folder,out_folder):
    imgs_path = folder+'/'+'*.jpg'
    imgs_path2 = folder +'/'+'*.png'
#     mask_path = mask_folder+'/'+'*.png'


    all_imgs  = [f for f in glob.glob(imgs_path)]
    all_imgs2  = [f for f in glob.glob(imgs_path2)]
    
    all_img=all_imgs.extend(all_imgs2)
#     all_masks  = [f for f in glob.glob(mask_path)]

#     print(len(all_imgs))
#     print(len(all_masks))

    all_imgs = sorted(all_imgs)
#     all_masks = sorted(all_masks)
    resize_gray(all_imgs,out_folder)
#     resize_gray(all_masks,out_folder_mask,f)

# root_dir = "datasets/brainmri"
source_dir = './data/skinISBI2016/skin_yolo_res/images/test'
out_dir = './data/skinISBI2016/skin_yolo_res/images/test_square'

# source_dir = './data/brain_mri/brain_yolo_res/images/test'
# out_dir = './data/brain_mri/brain_yolo_res/images/test_square'

# source_dir = './data/BUSI/busi_yolo_res/images/test'
# out_dir = "./data/BUSI/busi_yolo_res/images/test_square"

from pathlib import Path
Path(out_dir).mkdir(parents=True, exist_ok=True)

read_and_resize_images(source_dir,out_dir)

# for sub_folder in subfolders:
#     folder_fname = sub_folder
#     middle_folder_name = out_dir+'/'+folder_fname
#     isExist = os.path.exists(middle_folder_name)
#     if not isExist:
#         os.mkdir(middle_folder_name)
#     for sub_sub_folder in subsubfolders:      
#         out_folder_name = middle_folder_name +'/'+sub_sub_folder
#         isExist = os.path.exists(out_folder_name)
#         if not isExist:
#             os.mkdir(out_folder_name)
#         source_folder = source_dir+'/'+sub_folder+'/'+sub_sub_folder
#         print(source_folder)
#         print(out_folder_name)
#         read_and_resize_images(source_folder,out_dir)

# # threshold mask

def threshold_gray(all_imgs,out_path_img,f):
    
    for ind,img_name in enumerate(all_imgs):
        
        # Read the original image and know its type
        if img_name.endswith('png'):
            img1 = cv2.imread(img_name,0)
        else:
            img1 = cv2.imread(img_name)
#         img1_resize = cv2.resize(img1, (f, f), 
#                interpolation = cv2.INTER_NEAREST)
#         print(np.unique(img1))
        img1_threshold = img1.copy()
#         img1_threshold[img1<=10]=0
#         img1_threshold[img1>10]=255
        print(np.unique(img1_threshold))
        
        # Obtain the size of the original image
#         [m, n, c] = img1.shape

#         img2 = np.zeros((m//f, n//f, c), dtype=np.int)

#         for k in range(c):
#             for i in range(0, m, f):
#                 for j in range(0, n, f):
#                     try:

#                         img2[i//f][j//f][k] = img1[i][j][k]
#                     except IndexError:
#                         pass



#         full_fname = os.path.basename(img_name)
#         img_path = out_path_img+'/'+full_fname[:-4]+'.png'
#         cv2.imwrite(img_path, img1_threshold[:,:,0])

def read_and_threshold_images(folder,out_folder,f):
    imgs_path = folder+'/'+'*.jpg'
    imgs_path2 = folder +'/'+'*.png'
#     mask_path = mask_folder+'/'+'*.png'


    all_imgs  = [f for f in glob.glob(imgs_path)]
    all_imgs2  = [f for f in glob.glob(imgs_path2)]
    
    all_img=all_imgs.extend(all_imgs2)
#     all_masks  = [f for f in glob.glob(mask_path)]

#     print(len(all_imgs))
#     print(len(all_masks))

    all_imgs = sorted(all_imgs)
#     all_masks = sorted(all_masks)

    threshold_gray(all_imgs,out_folder,f)

# root_dir = "datasets/brainmri"
source_dir = './data/BUSI/hr'
out_dir = "./data/BUSI/hr2"

# source_dir = './data/skinISBI2016/hr_resize1024'
# out_dir = "./data/skinISBI2016/lr_resize256"

isExist = os.path.exists(out_dir)
if not isExist:
    os.mkdir(out_dir)

# subfolders = [ f.path for f in os.scandir(root_dir) if f.is_dir() ]
subfolders = [ 'labels']
subsubfolders = [ 'train','test']

f=256

for sub_sub_folder in subsubfolders:
    folder_fname = sub_sub_folder
    middle_folder_name = out_dir+'/'+folder_fname
    isExist = os.path.exists(middle_folder_name)
    if not isExist:
        os.mkdir(middle_folder_name)
    for sub_folder in subfolders:      
        out_folder_name = middle_folder_name +'/'+sub_folder
        isExist = os.path.exists(out_folder_name)
        if not isExist:
            os.mkdir(out_folder_name)
        source_folder = source_dir+'/'+sub_folder+'/'+sub_sub_folder
        print(source_folder)
        print(out_folder_name)
        read_and_threshold_images(source_folder,out_folder_name,f)

import shutil
shutil.rmtree("./data/brain_mri/small_region_hr/labels")

all_imgs  = sorted(glob.glob('./data/BUSI/hr/labels/test/*.png'))

# # small region



# root_dir = "datasets/brainmri"
source_dir = '../data/data4to1/small_regions_hr'
out_dir = "../data/data4to1/small_regions_downsample4x"

isExist = os.path.exists(out_dir)
if not isExist:
    os.mkdir(out_dir)

# subfolders = [ f.path for f in os.scandir(root_dir) if f.is_dir() ]
subsubfolders = ['images' , 'masks']
subfolders = ['train', 'test']
f=4

for sub_folder in subfolders:
    folder_fname = sub_folder
    middle_folder_name = out_dir+'/'+folder_fname
    isExist = os.path.exists(middle_folder_name)
    if not isExist:
        os.mkdir(middle_folder_name)
    for sub_sub_folder in subsubfolders:      
        out_folder_name = middle_folder_name +'/'+sub_sub_folder
        isExist = os.path.exists(out_folder_name)
        if not isExist:
            os.mkdir(out_folder_name)
        source_folder = source_dir+'/'+sub_folder+'/'+sub_sub_folder
        read_and_downsample_images(source_folder,out_folder_name,f)


category = 'malignant'
foldername_img = category+'_image'
foldername_mask = category+'_mask'


#downsample factor
f=4

imgs_path = root_dir+'/'+foldername_img+'/'+'*.png'
mask_path = root_dir+'/'+foldername_mask+'/'+'*_mask*.png'


# Path
out_path_img = os.path.join(out_dir, foldername_img)
out_path_mask = os.path.join(out_dir, foldername_mask)
# print(out_path_img)
# Create the directory
# 'GeeksForGeeks' in
# '/home / User / Documents'
os.mkdir(out_path_img)
os.mkdir(out_path_mask)

all_imgs  = [f for f in glob.glob(imgs_path)]
all_masks  = [f for f in glob.glob(mask_path)]

print(len(all_imgs))
print(len(all_masks))

all_imgs = sorted(all_imgs)
all_masks = sorted(all_masks)

print(all_imgs[1])
print(all_masks[1])

## mask

for ind,mask_name in enumerate(all_masks):
    # Read the original image and know its type
    img1 = cv2.imread(mask_name, 0)
    
    # Obtain the size of the original image
    [m, n] = img1.shape
#     print('Image Shape:', m, n)
    
    # Down sampling
  
    # Assign a down sampling rate
    # Here we are down sampling the
    # image by 4
#     f = 4

    # Create a matrix of all zeros for
    # downsampled values
    img2 = np.zeros((m//f, n//f), dtype=np.int)

    # Assign the down sampled values from the original
    # image according to the down sampling frequency.
    # For example, if the down sampling rate f=2, take
    # pixel values from alternate rows and columns
    # and assign them in the matrix created above
    for i in range(0, m, f):
        for j in range(0, n, f):
            try:

                img2[i//f][j//f] = img1[i][j]
            except IndexError:
                pass
    
#     [m, n] = img2.shape
#     print('Downsampled Image Shape:', m, n)
    
#     imgs = all_imgs[ind]
    full_fname = os.path.basename(mask_name)
    img_path = out_path_mask+'/'+full_fname
#     print(img_path)
    cv2.imwrite(img_path, img2)

## img

for ind,img_name in enumerate(all_imgs):
    # Read the original image and know its type
    img1 = cv2.imread(img_name, 0)
    
    # Obtain the size of the original image
    [m, n] = img1.shape
#     print('Image Shape:', m, n)
    
    # Down sampling
  
    # Assign a down sampling rate
    # Here we are down sampling the
    # image by 4
#     f = 4

    # Create a matrix of all zeros for
    # downsampled values
    img2 = np.zeros((m//f, n//f), dtype=np.int)

    # Assign the down sampled values from the original
    # image according to the down sampling frequency.
    # For example, if the down sampling rate f=2, take
    # pixel values from alternate rows and columns
    # and assign them in the matrix created above
    for i in range(0, m, f):
        for j in range(0, n, f):
            try:

                img2[i//f][j//f] = img1[i][j]
            except IndexError:
                pass
            
#     [m, n] = img2.shape
#     print('Downsampled Image Shape:', m, n)
    
#     imgs = all_imgs[ind]
    full_fname = os.path.basename(img_name)
    img_path = out_path_img+'/'+full_fname
    cv2.imwrite(img_path, img2)

# # single image processing and visualization

# Read the original image and know its type
img1 = cv2.imread('datasets/Dataset_BUSI_with_GT/benign_image/benign (1).png', 0)
  
# Obtain the size of the original image
[m, n] = img1.shape
print('Image Shape:', m, n)
  
# Show original image
print('Original Image:')
plt.imshow(img1, cmap="gray")

# Down sampling
  
# Assign a down sampling rate
# Here we are down sampling the
# image by 4
f = 4
  
# Create a matrix of all zeros for
# downsampled values
img2 = np.zeros((m//f, n//f), dtype=np.int)
  
# Assign the down sampled values from the original
# image according to the down sampling frequency.
# For example, if the down sampling rate f=2, take
# pixel values from alternate rows and columns
# and assign them in the matrix created above
for i in range(0, m, f):
    for j in range(0, n, f):
        try:
  
            img2[i//f][j//f] = img1[i][j]
        except IndexError:
            pass

[m, n] = img2.shape
print('Image Shape:', m, n) 

# Show down sampled image
print('Down Sampled Image:')
plt.imshow(img2, cmap="gray")
