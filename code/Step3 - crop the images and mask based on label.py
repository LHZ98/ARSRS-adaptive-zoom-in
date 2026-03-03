# Converted from Step3 - crop the images and mask based on label.ipynb

import os   
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import pyplot
import glob
####################hr
# label_path = "./data/skinISBI2016/yolo_lr256/train/labels"
# images_path = "./data/skinISBI2016/hr_resize1024/images/train"
# masks_path = "./data/skinISBI2016/hr_resize1024/labels/train"

# out_path_image = "./data/skinISBI2016/small_region_hr1024/images/train"
# out_path_mask =  "./data/skinISBI2016/small_region_hr1024/labels/train"

# label_path = "./data/brain_mri/foryolo_downsample2x/valid/labels"
# images_path = "./data/brain_mri/hr/images/test"
# masks_path = "./data/brain_mri/hr/labels/test"

# out_path_image = "./data/brain_mri/small_region_hr/images/test"
# out_path_mask =  "./data/brain_mri/small_region_hr/labels/test"

# label_path = "./data/BUSI/yolo_lr256/valid/labels"
# images_path = "./data/BUSI/hr_resize512/images/test"
# masks_path = "./data/BUSI/hr_resize512/labels/test"

# out_path_image = "./data/BUSI/small_region_hr512/images/test"
# out_path_mask =  "./data/BUSI/small_region_hr512/labels/test"
####################lr
# label_path = "./data/skinISBI2016/yolo_lr256/valid/labels"
# images_path = "./data/skinISBI2016/lr_resize256/images/test"
# masks_path = "./data/skinISBI2016/lr_resize256/labels/test"

# out_path_image = "./data/skinISBI2016/small_region_lr256/images/test"
# out_path_mask =  "./data/skinISBI2016/small_region_lr256/labels/test"

# label_path = "./data/brain_mri/foryolo_downsample2x/valid/labels"
# images_path = "./data/brain_mri/downsample2x/images/test"
# masks_path = "./data/brain_mri/downsample2x/labels/test"

# out_path_image = "./data/brain_mri/small_region_downsample2x/images/test"
# out_path_mask =  "./data/brain_mri/small_region_downsample2x/labels/test"


# label_path = "./data/BUSI/yolo_lr256/train/labels"
# images_path = "./data/BUSI/lr_resize256/images/train"
# masks_path = "./data/BUSI/lr_resize256/labels/train"

# out_path_image = "./data/BUSI/small_region_lr256/images/train"
# out_path_mask =  "./data/BUSI/small_region_lr256/labels/train"


#################### yolo res lr
# label_path = './runs/detect/predict_brain/labels'
# images_path = "./data/brain_mri/downsample2x/images/test"
# masks_path = "./data/brain_mri/downsample2x/labels/test"

# out_path_image = "./data/brain_mri/brain_yolo_res/images/test"
# out_path_mask =  "./data/brain_mri/brain_yolo_res/labels/test"

label_path = './runs/detect/predict_skin/labels'
images_path = "../data/skinISBI2016/lr_resize256/images/test"
masks_path = "../data/skinISBI2016/lr_resize256/labels/test"

out_path_image = "../data/skinISBI2016/skin_yolo_res/images/test"
out_path_mask =  "../data/skinISBI2016/skin_yolo_res/labels/test"

# label_path = './runs/detect/predict_busi/labels'
# images_path = "./data/BUSI/lr_resize256/images/test"
# masks_path = "./data/BUSI/lr_resize256/labels/test"

# out_path_image = "./data/BUSI/busi_yolo_res/images/test"
# out_path_mask =  "./data/BUSI/busi_yolo_res/labels/test"


#################### yolo res hr
# label_path = './runs/detect/predict_brain/labels'
# images_path = "./data/brain_mri/hr/images/test"
# masks_path = "./data/brain_mri/hr/labels/test"

# out_path_image = "./data/brain_mri/brain_yolo_res_hr/images/test"
# out_path_mask =  "./data/brain_mri/brain_yolo_res_hr/labels/test"

# label_path = './runs/detect/predict_skin/labels'
# images_path = "./data/skinISBI2016/hr_resize1024/images/test"
# masks_path = "./data/skinISBI2016/hr_resize1024/labels/test"

# out_path_image = "./data/skinISBI2016/skin_yolo_res_hr/images/test"
# out_path_mask =  "./data/skinISBI2016/skin_yolo_res_hr/labels/test"

# label_path = './runs/detect/predict_busi/labels'
# images_path = "./data/BUSI/hr_resize512/images/test"
# masks_path = "./data/BUSI/hr_resize512/labels/test"

# out_path_image = "./data/BUSI/busi_yolo_res_hr/images/test"
# out_path_mask =  "./data/BUSI/busi_yolo_res_hr/labels/test"
from pathlib import Path
Path(out_path_image).mkdir(parents=True, exist_ok=True)
Path(out_path_mask).mkdir(parents=True, exist_ok=True)


# if not os.path.exists(out_path_image):
#     os.mkdir(out_path_image)
# if not os.path.exists(out_path_mask):
#     os.mkdir(out_path_mask)


all_label_files = sorted(os.listdir(label_path))  
all_images = sorted(os.listdir(images_path))  
all_masks = sorted(os.listdir(masks_path))  

# print(all_files)

# import glob
# import os
# for f in all_images: 
#     if f.endswith(".txt"):
#         os.remove(f)

print(len(all_label_files))
print(len(all_images))
print(len(all_masks))

# # based on textfile detection res

for ind,txtfile_name in enumerate(all_label_files):
# txtfile_name = all_files[0]
    file_path = label_path+'/'+txtfile_name
#     print(all_files[0])
    file1 = open(file_path, 'r')
    Lines = file1.readlines()

#     parts = txtfile_name.split('.')[0]
#     print(parts)

#     patient_num = parts.split('_p')[0]
#     print(patient_num)

#     patient_folder = patient_num [:21]
#     print(patient_folder)

    print(txtfile_name)
#     print(all_images[ind])
#     print(all_masks[ind])
#     patient_path = alldata_path+'/'+patient_folder

# #########################brain
#     img_name = txtfile_name[:-4]+'.jpg'
#     mask_name = txtfile_name[:-4]+'_mask.png'
#########################skin
    img_name = txtfile_name[:-4]+'.jpg'
    mask_name = txtfile_name[:-4]+'_Segmentation.png'
# # #########################busi
#     img_name = txtfile_name[:-4]+'.png'
#     mask_name = txtfile_name[:-4]+'_mask.png'    
    
    print(img_name)
    print(mask_name)

    
    img_path = images_path + '/' + img_name
    mask_path = masks_path + '/' + mask_name
    img_basename = os.path.basename(img_path)
    
    image = Image.open(img_path)
    m,n = image.size
    mask = Image.open(mask_path).convert('L')

#     print(img_path)

    # reading each line  
    cnt = 0

    for line in Lines:
        cnt = cnt+1

        words = line.split()
#         print(words) 
        x = float(words[1])
        y = float(words[2])
        w = float(words[3])
        h = float(words[4])

        xmax = (2*m*x+m*w)/2
        xmin = 2*m*x-xmax
        ymax = (2*n*y+n*h)/2
        ymin = 2*n*y-ymax
#         print(xmin, ymin, xmax, ymax)

#         image_crop = image.crop((xmin-6, ymin-6, xmax+6, ymax+6))
#         mask_crop = mask.crop((xmin-6, ymin-6, xmax+6, ymax+6))

        image_crop = image.crop((xmin-3, ymin-3, xmax+3, ymax+3))
        mask_crop = mask.crop((xmin-3, ymin-3, xmax+3, ymax+3))
        
        image_save_name = out_path_image+'/'+img_basename[:-4]+'_'+str(cnt)+'.png'
        mask_save_name = out_path_mask+'/'+img_basename[:-4]+'_'+str(cnt)+'.png'
#         print(image_save_name)
#         print(mask_save_name)

#         image_crop.save(image_save_name)
#         mask_crop.save(mask_save_name)

# # all files


for ind,txtfile_name in enumerate(all_label_files):
# txtfile_name = all_files[0]
    file_path = label_path+'/'+txtfile_name
#     print(all_files[0])
    file1 = open(file_path, 'r')
    Lines = file1.readlines()

#     parts = txtfile_name.split('.')[0]
#     print(parts)

#     patient_num = parts.split('_p')[0]
#     print(patient_num)

#     patient_folder = patient_num [:21]
#     print(patient_folder)

    print(txtfile_name)
    print(all_images[ind])
    print(all_masks[ind])
#     patient_path = alldata_path+'/'+patient_folder

    img_path = images_path + '/' + all_images[ind]
    mask_path = masks_path + '/' + all_masks[ind]
    img_basename = os.path.basename(img_path)
    
    image = Image.open(img_path)
    m,n = image.size
    mask = Image.open(mask_path).convert('L')

#     print(img_path)

    # reading each line  
    cnt = 0

    for line in Lines:
        cnt = cnt+1

        words = line.split()
#         print(words) 
        x = float(words[1])
        y = float(words[2])
        w = float(words[3])
        h = float(words[4])

        xmax = (2*m*x+m*w)/2
        xmin = 2*m*x-xmax
        ymax = (2*n*y+n*h)/2
        ymin = 2*n*y-ymax
#         print(xmin, ymin, xmax, ymax)

        image_crop = image.crop((xmin-6, ymin-6, xmax+6, ymax+6))
        mask_crop = mask.crop((xmin-6, ymin-6, xmax+6, ymax+6))

        image_save_name = out_path_image+'/'+img_basename[:-4]+'_'+str(cnt)+'.png'
        mask_save_name = out_path_mask+'/'+img_basename[:-4]+'_'+str(cnt)+'.png'
#         print(image_save_name)
#         print(mask_save_name)

        image_crop.save(image_save_name)
        mask_crop.save(mask_save_name)

# # figure display 

# create figure
fig = plt.figure(figsize=(10, 7))
  
# setting values to rows and column variables
rows = 2
columns = 2
  
# Adds a subplot at the 1st position
fig.add_subplot(rows, columns, 1)
  
# showing image
plt.imshow(image)
plt.axis('off')
plt.title("First")
  
# Adds a subplot at the 2nd position
fig.add_subplot(rows, columns, 2)
  
# showing image
plt.imshow(mask)
plt.axis('off')
plt.title("Second")
  
# Adds a subplot at the 3rd position
fig.add_subplot(rows, columns, 3)
  
# showing image
plt.imshow(image_crop)
plt.axis('off')
plt.title("Third")
  
# Adds a subplot at the 4th position
fig.add_subplot(rows, columns, 4)
  
# showing image
plt.imshow(mask_crop)
plt.axis('off')
plt.title("Fourth")

from PIL import Image
df_antt = df

for ind,img_name in enumerate(all_imgs):
    img = os.path.basename(img_name)
    ls_bbox = df_antt.loc[df_antt.image_name == img].drop("image_name",axis = 1).apply(lambda x: x.to_dict(),axis = 1).to_list()
    img_dim = Image.open(os.path.join(ASSETS_DIRECTORY,'benign_image',img)).size
    ls_out = []

    for bbox in ls_bbox:
        bbox_x = (bbox["xmin"] + bbox["xmax"]) / (2 * img_dim[0])
        bbox_y = (bbox["ymin"] + bbox["ymax"]) / (2 * img_dim[1])
        bbox_w = (bbox["xmax"] - bbox["xmin"]) / img_dim[0]
        bbox_h = (bbox["ymax"] - bbox["ymin"]) / img_dim[1]
        class_id = bbox["label"]
        ls_out.append("{} {:.3f} {:.3f} {:.3f} {:.3f}".format(class_id,bbox_x,bbox_y,bbox_w,bbox_h))

    fl_nm = os.path.join(out_path,img.replace("png","txt"))
    print("\n".join(ls_out),file = open(fl_nm,"w"))

import shutil
shutil.rmtree("./data/skinISBI2016/skin_yolo_res/")
