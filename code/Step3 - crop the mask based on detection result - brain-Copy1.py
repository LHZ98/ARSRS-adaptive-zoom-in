# Converted from Step3 - crop the mask based on detection result - brain-Copy1.ipynb

import os   
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import pyplot

root_path = "runs/detect/predict2/labels"
alldata_path = "alldata/brainmri_downsample4x"
out_path = "segdata/brainmri_downsample4x"

os.mkdir(out_path)


all_files = os.listdir(root_path)   
# print(all_files)


for txtfile_name in all_files:
# txtfile_name = all_files[0]
    file_path = root_path+'/'+txtfile_name
#     print(all_files[0])
    file1 = open(file_path, 'r')
    Lines = file1.readlines()

    parts = txtfile_name.split('.')[0]
    print(parts)

    patient_num = parts.split('_p')[0]
    print(patient_num)

    patient_folder = patient_num [:21]
    print(patient_folder)


    patient_path = alldata_path+'/'+patient_folder

    img_path = patient_path +'/' + patient_num +'.tif'
    mask_path = patient_path +'/' + patient_num +'_mask.tif'

    image = Image.open(img_path)
    m,n = image.size
    mask = Image.open(mask_path)

    print(img_path)

    # reading each line  
    cnt = 0

    for line in Lines:
        cnt = cnt+1

        words = line.split()
        print(words) 
        x = float(words[1])
        y = float(words[2])
        w = float(words[3])
        h = float(words[4])

        xmax = (2*m*x+m*w)/2
        xmin = 2*m*x-xmax
        ymax = (2*n*y+n*h)/2
        ymin = 2*n*y-ymax
        print(xmin, ymin, xmax, ymax)

        image_crop = image.crop((xmin-6, ymin-6, xmax+6, ymax+6))
        mask_crop = mask.crop((xmin-6, ymin-6, xmax+6, ymax+6))

        image_save_name = out_path+'/'+patient_num+'_'+str(cnt)+'.tif'
        mask_save_name = out_path+'/'+patient_num+'_'+str(cnt)+'_mask.tif'
        print(image_save_name)
        print(mask_save_name)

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
