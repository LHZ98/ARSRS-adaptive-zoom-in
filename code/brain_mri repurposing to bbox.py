# Converted from brain_mri repurposing to bbox.ipynb

%matplotlib inline

#
# # Repurposing masks into bounding boxes
#
# The following example illustrates the operations available
# the `torchvision.ops <ops>` module for repurposing
# segmentation masks into object localization annotations for different tasks
# (e.g. transforming masks used by instance and panoptic segmentation
# methods into bounding boxes used by object detection methods).

# sphinx_gallery_thumbnail_path = "../../gallery/assets/repurposing_annotations_thumbnail.png"

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

import torchvision.transforms.functional as F

%matplotlib inline

plt.rcParams['figure.figsize'] = (10.0, 8.0) # set default size of plots
plt.rcParams['image.interpolation'] = 'nearest'
plt.rcParams['image.cmap'] = 'gray'

%load_ext autoreload
%autoreload 2
ASSETS_DIRECTORY = "./data/brain_mri/hr/test/images"
ASSETS_DIRECTORY_LABEL = "./data/brain_mri/hr/test/masks"

# f=3
plt.rcParams["savefig.bbox"] = "tight"


def show(imgs):
    if not isinstance(imgs, list):
        imgs = [imgs]
    fix, axs = plt.subplots(ncols=len(imgs), squeeze=False)
    for i, img in enumerate(imgs):
        img = img.detach()
        img = F.to_pil_image(img)
        axs[0, i].imshow(np.asarray(img))
        axs[0, i].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])

import glob
imgs_path = ASSETS_DIRECTORY+'/*.jpg'
mask_path = ASSETS_DIRECTORY_LABEL+'/*.jpg'
all_imgs  = [f for f in glob.glob(imgs_path)]
all_masks  = [f for f in glob.glob(mask_path)]
print(len(all_imgs))
print(len(all_masks))
all_imgs = sorted(all_imgs)
all_masks = sorted(all_masks)

print(all_imgs[1])
print(all_masks[1])
# print(all_masks)

from PIL import Image

for i in range(0,1):
    
    mask_name=all_masks[i]
    masks = Image.open(mask_name)
    masks.size

    plt.imshow(masks)
    plt.show()

    image_name = all_imgs[i]
    images = Image.open(image_name)
    images.size
    
    plt.imshow(images)
    plt.show()

import pandas as pd
df = []
df = pd.DataFrame(columns=['image_name','label','xmin','ymin','xmax','ymax'])

import os
from torchvision.io import read_image
from PIL import Image
from torchvision.ops import masks_to_boxes
from torchvision import transforms
import torchvision.transforms.functional as TF

cnt = 0
for ind,mask_name in enumerate(all_masks):
#     masks = read_image(mask_name)
    
#     print(mask_name)
    masks = Image.open(mask_name)
    
#     masks = TF.to_tensor(masks)
    masks = transforms.ToTensor()(masks)
#     print(masks)
#     print(masks.size())
    tt = torch.nonzero(masks)
#     print(tt.size()[0])
    if tt.size()[0] != 0: 
        cnt = cnt+1
        boxes = masks_to_boxes(masks)

    #     imgs = all_imgs[ind]
        full_fname = os.path.basename(mask_name)
#         parts = full_fname.split('_')
#         img_name = parts[0:4]
#         img_path = ASSETS_DIRECTORY+'/'+full_fname[:-9]+'.tif'
    #     img = read_image(img_path)

    #     drawn_boxes = draw_bounding_boxes(img, boxes, colors="red")
    #     show(drawn_boxes)
    #     print(imgs)
    #     print(boxes.numpy())

        boxes_coordinates = boxes.numpy()[0]
    #     print(boxes_coordinates)

        df = df.append({'image_name': full_fname[:-4]+'.jpg', 
                        'label': '0', 
                        'xmin':boxes_coordinates[0],
                        'ymin':boxes_coordinates[1],
                        'xmax':boxes_coordinates[2],
                        'ymax':boxes_coordinates[3]}, ignore_index=True) 
print(cnt)

df

df.to_csv('./data/brain_mri/hr/test_labels.csv')

# f=4

from PIL import Image
df_antt = df
ASSETS_DIRECTORY_BOXES = "./data/brain_mri/hr/test/images"
col_list = df['image_name'].to_numpy()

for ind,img_name in enumerate(col_list):
    img = os.path.basename(img_name)
    
#     print(img)
    ls_bbox = df_antt.loc[df_antt.image_name == img].drop("image_name",axis = 1).apply(lambda x: x.to_dict(),axis = 1).to_list()
    img=img[:-9]+'.jpg'
    img_dim = Image.open(os.path.join(ASSETS_DIRECTORY,img)).size
#     img_dim = [256//f,375//f]
    ls_out = []

    for bbox in ls_bbox:
        bbox_x = (bbox["xmin"] + bbox["xmax"]) / (2 * img_dim[0])
        bbox_y = (bbox["ymin"] + bbox["ymax"]) / (2 * img_dim[1])
        bbox_w = (bbox["xmax"] - bbox["xmin"]) / img_dim[0]
        bbox_h = (bbox["ymax"] - bbox["ymin"]) / img_dim[1]
        class_id = bbox["label"]
        ls_out.append("{} {:.3f} {:.3f} {:.3f} {:.3f}".format(class_id,bbox_x,bbox_y,bbox_w,bbox_h))

    fl_nm = os.path.join(ASSETS_DIRECTORY_BOXES,img.replace("jpg","txt"))
    print("\n".join(ls_out),file = open(fl_nm,"w"))

from PIL import Image
df_antt = df
ASSETS_DIRECTORY_BOXES = "./data/brain_mri/hr/train/images"
col_list = df['image_name'].to_numpy()
for ind,img_name in enumerate(col_list):
    img = os.path.basename(img_name)

img[:-9]

# # change tif to png

import os
import cv2
import glob
imgs_path = ASSETS_DIRECTORY+'/*/'+'*.tif'
mask_path = ASSETS_DIRECTORY+'/*/'+'*_mask*.tif'
all_imgs  = [f for f in glob.glob(imgs_path)]
all_masks  = [f for f in glob.glob(mask_path)]

for ind,filename in enumerate(all_imgs):

    if filename.endswith("mask.tif"):
        continue
    else:
#         print(filename)
#         print(type(filename))
#         print("\n")
        image = cv2.imread(filename)
#         print(filename[:-4])
        cv2.imwrite("{}.png".format(filename[:-4]), image)
        continue

mask_path = ASSETS_DIRECTORY+'/*/'+'*.txt'
all_masks  = [f for f in glob.glob(mask_path)]
for ind,filename in enumerate(all_masks):
#     print(filename)
    os.remove(filename)

os.listdir()

# ## Masks
# In tasks like instance and panoptic segmentation, masks are commonly defined, and are defined by this package,
# as a multi-dimensional array (e.g. a NumPy array or a PyTorch tensor) with the following shape:
#
#       (num_objects, height, width)
#
# Where num_objects is the number of annotated objects in the image. Each (height, width) object corresponds to exactly
# one object. For example, if your input image has the dimensions 224 x 224 and has four annotated objects the shape
# of your masks annotation has the following shape:
#
#       (4, 224, 224).
#
# A nice property of masks is that they can be easily repurposed to be used in methods to solve a variety of object
# localization tasks.
#

# ## Converting Masks to Bounding Boxes
# For example, the :func:`~torchvision.ops.masks_to_boxes` operation can be used to
# transform masks into bounding boxes that can be
# used as input to detection models such as FasterRCNN and RetinaNet.
# We will take images and masks from the [PenFudan Dataset](https://www.cis.upenn.edu/~jshi/ped_html/).
#

from torchvision.io import read_image

# img_path = os.path.join(ASSETS_DIRECTORY, "benign (1).png")
# mask_path = os.path.join(ASSETS_DIRECTORY, "benign (1)_mask.png")
# img = read_image(img_path)
# mask = read_image(mask_path)
img = read_image(all_imgs[0])
mask = read_image(all_masks[0])

# Here the masks are represented as a PNG Image, with floating point values.
# Each pixel is encoded as different colors, with 0 being background.
# Notice that the spatial dimensions of image and mask match.
#

print(mask.size())
print(img.size())
print(mask)

# We get the unique colors, as these would be the object ids.
obj_ids = torch.unique(mask)

# first id is the background, so remove it.
obj_ids = obj_ids[1:]

# split the color-encoded mask into a set of boolean masks.
# Note that this snippet would work as well if the masks were float values instead of ints.
masks = mask == obj_ids[:, None, None]

# Now the masks are a boolean tensor.
# The first dimension in this case 3 and denotes the number of instances: there are 3 people in the image.
# The other two dimensions are height and width, which are equal to the dimensions of the image.
# For each instance, the boolean tensors represent if the particular pixel
# belongs to the segmentation mask of the image.
#

print(masks.size())
print(masks)

# Let us visualize an image and plot its corresponding segmentation masks.
# We will use the :func:`~torchvision.utils.draw_segmentation_masks` to draw the segmentation masks.
#

from torchvision.utils import draw_segmentation_masks

drawn_masks = []

# img = torch.zeros((1, 200, 200))
img = img.expand(3,*img.shape[1:])

for mask in masks:
    drawn_masks.append(draw_segmentation_masks(img, mask, alpha=0.8, colors="blue"))

show(drawn_masks)

# To convert the boolean masks into bounding boxes.
# We will use the :func:`~torchvision.ops.masks_to_boxes` from the torchvision.ops module
# It returns the boxes in ``(xmin, ymin, xmax, ymax)`` format.
#

from torchvision.ops import masks_to_boxes

boxes = masks_to_boxes(masks)
print(boxes.size())
print(boxes)

# As the shape denotes, there are 3 boxes and in ``(xmin, ymin, xmax, ymax)`` format.
# These can be visualized very easily with :func:`~torchvision.utils.draw_bounding_boxes` utility
# provided in `torchvision.utils <utils>`.
#

from torchvision.utils import draw_bounding_boxes

drawn_boxes = draw_bounding_boxes(img, boxes, colors="red")
show(drawn_boxes)

all_imgs[100]
