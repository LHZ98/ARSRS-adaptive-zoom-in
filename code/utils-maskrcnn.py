# Converted from utils-maskrcnn.ipynb

import os
import torch
import numpy as np
import torch.utils.data
from PIL import Image
import io

class PennFudanDataset(torch.utils.data.Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        # load all image files, sorting them to ensure that they are aligned
        self.imgs = list(sorted(os.listdir(os.path.join(root, "images/train"))))
        self.masks = list(sorted(os.listdir(os.path.join(root, "labels/train"))))
#         filenames = sorted(os.listdir(folder_path))
        self.imgs  = [f for f in self.imgs if f.endswith('.png') or f.endswith('.jpg') and not f.startswith('.')]
        self.masks  = [f for f in self.masks if f.endswith('.png') or f.endswith('.jpg') and not f.startswith('.')]

    def __getitem__(self, idx):
        # load images ad masks
        img_path = os.path.join(self.root, "images/train", self.imgs[idx])
#         print(len(self.imgs))
#         print(len(self.masks))
#         print(img_path)
        mask_path = os.path.join(self.root, "labels/train", self.masks[idx])
#         print(img_path)
        img = Image.open(img_path).convert("RGB")
        # note that we haven't converted the mask to RGB,
        # because each color corresponds to a different instance with 0 being background
#         mask_path = [path for path in mask_path if path.startswith('b') or path.startswith('m')]
#         img_path = sorted(img_path)
#         mask_path = sorted(mask_path)
#         print(mask_path)
        mask = Image.open(mask_path).convert('1')
 
        mask = np.array(mask)
        # instances are encoded as different colors
        obj_ids = np.unique(mask)
        # first id is the background, so remove it
        obj_ids = obj_ids[1:]
 
        # split the color-encoded mask into a set of binary masks
        masks = mask == obj_ids[:, None, None]
 
        # get bounding box coordinates for each mask
        num_objs = len(obj_ids)
        boxes = []
        for i in range(num_objs):
            pos = np.where(masks[i])
            xmin = np.min(pos[1])
            xmax = np.max(pos[1])
            ymin = np.min(pos[0])
            ymax = np.max(pos[0])
            boxes.append([xmin, ymin, xmax, ymax])
 
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        # there is only one class
        labels = torch.ones((num_objs,), dtype=torch.int64)
        masks = torch.as_tensor(masks, dtype=torch.uint8)
 
        image_id = torch.tensor([idx])
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        # suppose all instances are not crowd
        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)
 
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd
 
        if self.transforms is not None:
            img, target = self.transforms(img, target)
 
        return img, target
 
    def __len__(self):
        return len(self.imgs)

class PennFudanDataset_test(torch.utils.data.Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        # load all image files, sorting them to ensure that they are aligned
        self.imgs = list(sorted(os.listdir(os.path.join(root, "images/test"))))
        self.masks = list(sorted(os.listdir(os.path.join(root, "labels/test"))))
#         filenames = sorted(os.listdir(folder_path))
        self.imgs  = [f for f in self.imgs if f.endswith('.png') or f.endswith('.jpg') and not f.startswith('.')]
        self.masks  = [f for f in self.masks if f.endswith('.png') or f.endswith('.jpg') and not f.startswith('.')]

    def __getitem__(self, idx):
        # load images ad masks
        img_path = os.path.join(self.root, "images/test", self.imgs[idx])
#         print(len(self.imgs))
#         print(len(self.masks))
#         print(img_path)
        mask_path = os.path.join(self.root, "labels/test", self.masks[idx])
#         print(img_path)
        img = Image.open(img_path).convert("RGB")
        # note that we haven't converted the mask to RGB,
        # because each color corresponds to a different instance with 0 being background
#         mask_path = [path for path in mask_path if path.startswith('b') or path.startswith('m')]
#         img_path = sorted(img_path)
#         mask_path = sorted(mask_path)
#         print(mask_path)
        mask = Image.open(mask_path).convert('1')
 
        mask = np.array(mask)
        # instances are encoded as different colors
        obj_ids = np.unique(mask)
        # first id is the background, so remove it
        obj_ids = obj_ids[1:]
 
        # split the color-encoded mask into a set of binary masks
        masks = mask == obj_ids[:, None, None]
 
        # get bounding box coordinates for each mask
        num_objs = len(obj_ids)
        boxes = []
        for i in range(num_objs):
            pos = np.where(masks[i])
            xmin = np.min(pos[1])
            xmax = np.max(pos[1])
            ymin = np.min(pos[0])
            ymax = np.max(pos[0])
            boxes.append([xmin, ymin, xmax, ymax])
 
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        # there is only one class
        labels = torch.ones((num_objs,), dtype=torch.int64)
        masks = torch.as_tensor(masks, dtype=torch.uint8)
 
        image_id = torch.tensor([idx])
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        # suppose all instances are not crowd
        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)
 
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd
 
        if self.transforms is not None:
            img, target = self.transforms(img, target)
 
        return img, target
 
    def __len__(self):
        return len(self.imgs)

dataset = PennFudanDataset('../data/skinISBI2016/lr_resize256')
dataset[10]

import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
 
# load a pre-trained model for classification and return only the features
# backbone = torchvision.models.mobilenet_v2(pretrained=True).features
 
# # FasterRCNN needs to know the number of output channels in a backbone. 
# # For mobilenet_v2, it's 1280. So we need to add it here
# backbone.out_channels = 1280
 
# # let's make the RPN generate 5 x 3 anchors per spatial
# # location, with 5 different sizes and 3 different aspect
# # ratios. We have a Tuple[Tuple[int]] because each feature
# # map could potentially have different sizes and aspect ratios 
# anchor_generator = AnchorGenerator(sizes=((32, 64, 128, 256, 512),),
#                                    aspect_ratios=((0.5, 1.0, 2.0),))
 
# # let's define what are the feature maps that we will use to perform the region of 
# # interest cropping, as well as the size of the crop after rescaling.
# # if your backbone returns a Tensor, featmap_names is expected to
# # be [0]. More generally, the backbone should return an OrderedDict[Tensor], 
# # and in featmap_names you can choose which feature maps to use.
# roi_pooler = torchvision.ops.MultiScaleRoIAlign(featmap_names=[0],
#                                                 output_size=7,
#                                                 sampling_ratio=2)
 
# put the pieces together inside a FasterRCNN model
# model = FasterRCNN(backbone,
#                    num_classes=2,
#                    rpn_anchor_generator=anchor_generator,
#                    box_roi_pool=roi_pooler)

import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.rpn import RPNHead
from torchvision.models.detection import ssd300_vgg16
      
def get_instance_segmentation_model(num_classes):
    # load an instance segmentation model pre-trained on COCO
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
    
     #create an anchor_generator for the FPN which by default has 5 outputs
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=tuple([(0.25, 0.5, 1.0, 2.0) for _ in range(5)]))

    model.rpn.anchor_generator = anchor_generator
    
    # 256 because that's the number of features that FPN returns
    model.rpn.head = RPNHead(256, anchor_generator.num_anchors_per_location()[0])

    # get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
 
    # replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
 
    # now get the number of input features for the mask classifier
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
 
    # and replace the mask predictor with a new one
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask,
                                                       hidden_layer,
                                                       num_classes)
 
    return model

print(torch.__version__) 

import utils
# from torchvision import transforms as T
import transforms as T
from engine import train_one_epoch, evaluate
 
def get_transform(train):
    transforms = []
    # converts the image, a PIL image, into a PyTorch Tensor
    transforms.append(T.ToTensor())
    if train:
        # during training, randomly flip the training images
        # and ground-truth for data augmentation
#         transforms.append(T.RandomHorizontalFlip(0.5))
        transforms.append(T.Resize(128, interpolation= 'bilinear', max_size=None, antialias=None))

    return T.Compose(transforms)

from pycocotools.coco import COCO

# use the PennFudan dataset and defined transformations
# os.environ["CUDA_VISIBLE_DEVICES"]="1" 

path='../data/skinISBI2016/lr_resize256/'
# path='./data/brain_mri/downsample2x/'
# path='./data/BUSI/lr_resize256/'


dataset = PennFudanDataset(path, get_transform(train=False))
dataset_test = PennFudanDataset_test(path, get_transform(train=False))
 
# split the dataset in train and test set
torch.manual_seed(1)
indices = torch.randperm(len(dataset)).tolist()
# dataset = torch.utils.data.Subset(dataset, indices[:-50])
# dataset_test = torch.utils.data.Subset(dataset_test, indices[-50:])
 
# define training and validation data loaders
data_loader = torch.utils.data.DataLoader(
    dataset, batch_size=4, shuffle=True, num_workers=4,
    collate_fn=utils.collate_fn)
 
data_loader_test = torch.utils.data.DataLoader(
    dataset_test, batch_size=1, shuffle=False, num_workers=4,
    collate_fn=utils.collate_fn)
 
device = torch.device('cuda:1') if torch.cuda.is_available() else torch.device('cpu')
 
# the dataset has two classes only - background and person
num_classes = 2
 
# get the model using the helper function
model = get_instance_segmentation_model(num_classes)
# move model to the right device
model.to(device)
 
# construct an optimizer
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005,
                            momentum=0.9, weight_decay=0.0005)
# optimizer = torch.optim.AdamW(params, lr=5e-5)
 
# the learning rate scheduler decreases the learning rate by 10x every 3 epochs
# lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
#                                                step_size=20,
#                                                gamma=0.1)
 

model = torchvision.models.detection.ssd300_vgg16()
model.eval()
x = [torch.rand(3, 300, 300), torch.rand(3, 500, 400)]
predictions = model(x)

len(dataset)
# dataset[0]

# training
num_epochs = 3
save_path = "maskrcnn_weight/skin"
for epoch in range(num_epochs):
    # train for one epoch, printing every 10 iterations
    train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=100)
 
    # update the learning rate
#     lr_scheduler.step()
     
    # evaluate on the test dataset
    evaluate(model, data_loader_test, device=device)
    # if epoch%5==0 and epoch>0:
    out_path = save_path + ".pt"
    torch.save(model.state_dict(), out_path)

load_path = "./maskrcnn_weight/skin.pt"
model.load_state_dict(torch.load(load_path))

import matplotlib.pyplot as plt

from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
# pick one image from the test set
img, gt = dataset_test[100]
 
# put the model in evaluation mode
model.eval()
with torch.no_grad():
    prediction = model([img.to(device)])
    pred = prediction[0]

img = (255.0 * (img - img.min()) / (img.max() - img.min())).to(torch.uint8)
img = img[:3, ...]
pred_labels = [f"{score:.3f}" for label, score in zip(pred["labels"], pred["scores"])]
pred_boxes = pred["boxes"].long()
output_image = draw_bounding_boxes(img, pred_boxes, pred_labels, colors="red")

masks = (pred["masks"] > 0.7).squeeze(1)
output_image = draw_segmentation_masks(output_image, masks, alpha=0.5, colors="blue")


plt.figure(figsize=(12, 12))
plt.imshow(output_image.permute(1, 2, 0))

import matplotlib.pyplot as plt
 
%matplotlib inline

gt_mask = gt['masks']
# val = gt_mask['masks']
img = Image.fromarray(img.mul(255).permute(1, 2, 0).byte().numpy())
gt = gt_mask.mul(255).permute(1, 2, 0).numpy()
mask = Image.fromarray(prediction[0]['masks'][0, 0].mul(255).byte().cpu().numpy())
plt.figure
plt.subplot(1,3,1)
plt.imshow(img,interpolation='nearest',cmap='gray')
plt.title("original image")
plt.subplot(1,3,2)
plt.imshow(gt,interpolation='nearest',cmap='gray')
plt.title(" gt masked ")
plt.subplot(1,3,3)
plt.imshow(mask,interpolation='nearest',cmap='gray')
plt.title(" predicted masked ")
plt.show()

%matplotlib inline
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

root = './data/skinISBI2016/lr_resize256'
out_path = './data_seg_res/mrcnn_skin_lr/'

# root = './data/brain_mri/downsample2x'
# out_path = './data_seg_res/mrcnn_brain_lr_/'

# root = './data/BUSI/lr_resize256'
# out_path = './data_seg_res/mrcnn_busi_lr_/'

Path(out_path).mkdir(parents=True, exist_ok=True)

imgs = list(sorted(os.listdir(os.path.join(root, "images/test"))))
masks = list(sorted(os.listdir(os.path.join(root, "images/test"))))
#         
imgs  = [f for f in imgs if f.endswith('.png') or f.endswith('.jpg') and not f.startswith('.')]
masks  = [f for f in masks if f.endswith('.png') or f.endswith('.jpg') and not f.startswith('.')]
filenames = sorted(masks)
# print(filenames)
# print(len(dataset_test))

for i in range(len(dataset_test)):
#     print(i)
    img, gt = dataset_test[i]

    # put the model in evaluation mode
    model.eval()
    with torch.no_grad():
        prediction = model([img.to(device)])
    if len(prediction[0]['masks']):
        gt_mask = gt['masks']
    #     print(np.unique(gt_mask))
        # val = gt_mask['masks']
        img = Image.fromarray(img.mul(255).permute(1, 2, 0).byte().numpy())
        gt = gt_mask.mul(255).permute(1, 2, 0).numpy()
        mask = Image.fromarray(prediction[0]['masks'][0, 0].round().mul(255).byte().cpu().numpy())
        
#         outname = './data_seg_res/mrcnnlrfullimage/'+'img_'+filenames[i+1]
        outname_mask = out_path+filenames[i]
#         plt.imsave(outname, np.array(img), cmap=cm.gray)
        plt.imsave(outname_mask, np.array(mask), cmap=cm.gray)
        
        plt.figure
        plt.subplot(1,3,1)
        plt.imshow(img,interpolation='nearest',cmap='gray')
        plt.title("original image")
        plt.subplot(1,3,2)
        plt.imshow(gt,interpolation='nearest',cmap='gray')
        plt.title(" gt masked ")
        plt.subplot(1,3,3)
        plt.imshow(mask,interpolation='nearest',cmap='gray')
        plt.title(" predicted masked ")
        plt.show()
    else:
        mask = np.zeros((256,256))
        outname_mask = out_path+filenames[i]
#         plt.imsave(outname, np.array(img), cmap=cm.gray)
        plt.imsave(outname_mask, np.array(mask), cmap=cm.gray)

len(dataset_test)

def dicescore(im1, im2):
    """
    Computes the Dice coefficient, a measure of set similarity.
    Parameters
    ----------
    im1 : array-like, bool
        Any array of arbitrary size. If not boolean, will be converted.
    im2 : array-like, bool
        Any other array of identical size. If not boolean, will be converted.
    Returns
    -------
    dice : float
        Dice coefficient as a float on range [0,1].
        Maximum similarity = 1
        No similarity = 0
        
    Notes
    -----
    The order of inputs for `dice` is irrelevant. The result will be
    identical if `im1` and `im2` are switched.
    """
    im1 = np.asarray(im1)#.astype(np.bool)
    im2 = np.asarray(im2)#.astype(np.bool)
    
#     print(np.unique(im2))
    if im1.shape != im2.shape:
        raise ValueError("Shape mismatch: im1 and im2 must have the same shape.")

    # Compute Dice coefficient
    intersection = sum(sum(im1*im2))
#     print('intersection:',intersection.sum())
#     print(im1.sum())
    im1sum = np.sum(im1)
    im2sum = np.sum(im2)
    return 2. * intersection /(im1sum+im2sum)#(im1.sum() + im2.sum())

def IoU(im1,im2):
    im1 = np.asarray(im1)#.astype(np.bool)
    im2 = np.asarray(im2)#.astype(np.bool)
    im1 = im1.squeeze()
    im2 = im2.squeeze()
    intersection = np.logical_and(im1, im2)
    union = np.logical_or(im1, im2)
    iou_score = np.sum(intersection) / np.sum(union)
    return iou_score

import time

# n_img = len(images_valid)

dice = []
iiou = []

for i in range(len(dataset_test)):
    img, gt = dataset_test[i]

    # put the model in evaluation mode
    model.eval()
    with torch.no_grad():
        start_time = time.time()
        prediction = model([img.to(device)])
        print("--- %s seconds ---" % (time.time() - start_time))
#     print(len(prediction[0]['masks']))
    if len(prediction[0]['masks']):
        gt_mask = gt['masks']
    #     print(np.unique(gt_mask))
        # val = gt_mask['masks']
    #     img = Image.fromarray(img.mul(255).permute(1, 2, 0).byte().numpy())
        gt = gt_mask.permute(1, 2, 0).numpy()
        mask = prediction[0]['masks'][0, 0].round().byte().cpu().numpy()
        gt=gt.squeeze()

    #     print(gt.shape)
    #     print(mask.shape)
        dice.append(dicescore(mask,gt))
        iiou.append(IoU(mask,gt))

dice0 = np.array(dice)
dice1 = dice0
dice1[np.isnan(dice0)] = 0
print(np.nanmean(dice0))
print(np.mean(dice1))

average = dice1[np.nonzero(dice1)].mean()
print(average)

# print(iou_)

iou0 = np.array(iiou)
iou1 = iou0
iou1[np.isnan(iou0)] = 0
print(np.nanmean(iou0))
print(np.mean(iou1))
