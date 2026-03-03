# Converted from utils-move files with conditions.ipynb

import os   
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import pyplot
import shutil


# root_path_img = "segdata/busi_hr_object/train_masks_pad"


# out_path_img = "metasr/OCTFullDataCross1Test/LR_bicubic/noiseX1.00srX2.00"


# root_path_img = "Pytorch-UNet/outputs/object_sr_from_downsample4x_images"

# root_path_img = 'segdata/busi_downsample4x_object/valid_images_detect_res_pad_v2'

root_path_img = 'segdata/busi_downsample4x_object/valid_masks_detect_res_pad_v3'
root_path_img_hr = 'segdata/busi_hr_object/valid_masks_detect_res_pad_v3'

# root_path_img = 'segdata/busi_hr_object/valid_images_detect_res_pad_sr_from_downsample4x'
# root_path_img = 'segdata/busi_hr_object/valid_images_detect_res'

# root_path_img = 'metasr/experiment/metarcan_2_2Cross1TestL1_pad_v3/results'
# out_path_img = 'segdata/busi_hr_object/valid_images_detect_res_pad_sr_from_downsample4x_v3'


# metasr/experiment/metarcan_2_2Cross1TestL1_pad_v2/results/
# root_path_img = 'segdata/busi_hr_object/valid_images_detect_res_4xsr'
# root_path_img = 'metasr/experiment/metarcanTest/results'
# segdata\busi_hr\smallregion_masks


# out_path_img = "metasr/OCTFullDataCross1Test/HR"
# out_path_img = "Pytorch-UNet/outputs/object_sr_from_downsample4x_image"
# out_path_img = "Pytorch-UNet/outputs/object_validset_hr_images"
# out_path_img = 'metasr/OCTFullDataCross1Test/HR'
out_path_img = 'metasr/OCTFullDataCross1Test_adap4_mask/LR_bicubic/noiseX1.00srX4.00'
out_path_img2 = 'metasr/OCTFullDataCross1Test_adap2_mask/LR_bicubic/noiseX1.00srX2.00'

out_path_img_hr = 'metasr/OCTFullDataCross1Test_adap4_mask/HR'
out_path_img2_hr = 'metasr/OCTFullDataCross1Test_adap2_mask/HR'
# out_path_img = 'metasr/OCTFullDataCross1Test/HR'

# root_path_img = 'segdata/busi_hr_fullimage/valid_masks_pad'
# out_path_img = '../UNeXt-pytorch/inputs/busi/masks/0'

if not os.path.exists(out_path_img):
    os.mkdir(out_path_img)
    
if not os.path.exists(out_path_img2):
    os.mkdir(out_path_img2)
    
if not os.path.exists(out_path_img_hr):
    os.mkdir(out_path_img_hr)

if not os.path.exists(out_path_img2_hr):
    os.mkdir(out_path_img2_hr)

import glob
import os   
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import pyplot
import shutil
import pathlib

root_path = "./data/BUSI/train/imgs"
# imgs_path = root_path+'/*.jpg'
# mask_path = root_path+'/*.txt'

# all_imgs  = [f for f in glob.glob(imgs_path)]

out_path_img = "./data/BUSI/hr/images/train"


p = pathlib.Path(out_path)
p.mkdir(parents=True, exist_ok=True)
# if not os.path.exists(out_path_img):
#     os.mkdir(out_path_img)
# out_path_mask = "./data/skinISBI2016/foryolo_downsample4x/train/labels"

import glob
import os   
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import pyplot
import shutil

# root_path = "./data/brain_mri/downsample2x/labels/train"
root_path = "./data/brain_mri/hr/test/images"

# imgs_path = root_path+'/*.jpg'
# mask_path = root_path+'/*.txt'

# all_imgs  = [f for f in glob.glob(imgs_path)]

# out_path_img = "./data/brain_mri/foryolo_downsample2x/train/images"
out_path_mask = "./data/brain_mri/foryolo_downsample2x/valid/labels"

import os   
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import pyplot
import shutil
# root_path = "./data/skinISBI2016/hr_resize1024/images/test"
# out_path = "./metasr/SkinCross1Test/HR"

# root_path = "./data/brain_mri/hr_0/test/images"
# out_path =  "./data/brain_mri/hr/images/test"

root_path = "./data/BUSI/downsample2x/images/test"
out_path = "./data/BUSI/yolo_lr256/valid/images"


# out_path = "./metasr/SkinCross1Test/LR_bicubic/noiseX1.00srX4.00"

from pathlib import Path
Path(out_path).mkdir(parents=True, exist_ok=True)

# if not os.path.exists(out_path):
#     os.mkdir(out_path)
    

def copyfiles(path,out_path_img):
    
    all_files = os.listdir(path)  
    imgs_path = root_path+'/*'
    all_imgs  = [f for f in glob.glob(imgs_path)]

#     mask_path = root_path+'/*.txt'
#     all_masks  = [f for f in glob.glob(mask_path)]

    
    for txtfile_name in all_imgs:

        imagename = os.path.basename(txtfile_name)


        img_path = path +'/' + imagename


#         image = Image.open(img_path)
#         m,n = image.size

        print(img_path)
        
        
        dest_img_path = out_path_img + '/'+ imagename
        

        print(dest_img_path)

        shutil.copyfile(img_path, dest_img_path)

copyfiles(root_path,out_path)

dt='skinISBI2016/lr256'
'brain' in dt

# rm -r ./data/skinISBI2016/foryolo_downsample4x/train/labels

# rm -r segdata/busi_downsample4x_object/valid_images_detect_res_v3/

import os
os.mkdir('metasr/OCTFullDataCross1Test_adap2_mask/LR_bicubic')

def copyfiles(path,path_hr,out_path_img,out_path_img2,out_path_img_hr,out_path_img2_hr):
    
    all_files = os.listdir(path)  
    
    for txtfile_name in all_files:

        imagename = os.path.basename(txtfile_name)

    #     print(imagename)


        img_path = path +'/' + imagename
        img_path_hr = path_hr +'/' + imagename


        image = Image.open(img_path)
        m,n = image.size
#         mask = Image.open(mask_path)

        print(img_path)
        
        if m<=128:
        
            dest_img_path = out_path_img + '/'+ imagename
            dest_img_path_hr = out_path_img_hr + '/'+ imagename
        
        else:
            dest_img_path = out_path_img2 + '/'+ imagename
            dest_img_path_hr = out_path_img2_hr + '/'+ imagename
        
        print(dest_img_path)
        print(dest_img_path_hr)

        shutil.copyfile(img_path, dest_img_path)
        shutil.copyfile(img_path_hr, dest_img_path_hr)

copyfiles(root_path_img,root_path_img_hr, out_path_img,out_path_img2,out_path_img_hr,out_path_img2_hr)

os.mkdir('metasr/OCTFullDataCross1Test/LR_bicubic/noiseX1.00srX4.00')

rm -r metasr/OCTFullDataCross1Test/HR

rm -r metasr/experiment/metarcan_2_2Cross1TestL1_pad

rm -r Pytorch-UNet/checkpoints_hr_128patches

os.mkdir('metasr/OCTFullDataCross1Test/HR')

mv metasr/OCTFullDataCross1Test metasr/OCTFullDataCross1Test_0226

import os
os.mkdir('metasr/OCTFullDataCross1Test/LR_bicubic')
os.mkdir('metasr/OCTFullDataCross1Test/LR_bicubic/noiseX1.00srX4.00')
