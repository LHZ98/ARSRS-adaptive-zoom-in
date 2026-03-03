import torch
import torch.nn.functional as F
from tqdm import tqdm
import scipy.ndimage
import numpy as np

from utils.dice_score import multiclass_dice_coeff, dice_coeff, iou_score


# @torch.inference_mode()
def evaluate(net, dataloader, device, amp):
    net.eval()
    num_val_batches = len(dataloader)
    dice_score = 0
    s_loss = 0
    iou = 0
    # iterate over the validation set
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
                image, mask_true = batch['image'], batch['mask']

                # move images and labels to correct device and type
                image = image.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                mask_true = mask_true.to(device=device, dtype=torch.long)

                # predict the mask
                mask_pred = net(image)

                if net.n_classes == 1:
                    assert mask_true.min() >= 0 and mask_true.max() <= 1, 'True mask indices should be in [0, 1]'
                    mask_pred = (F.sigmoid(mask_pred) > 0.5).float()
                    # compute the Dice score
                    dice_score += dice_coeff(mask_pred, mask_true, reduce_batch_first=False)
                    iou += iou_score(mask_pred, mask_true)
                else:
                    assert mask_true.min() >= 0 and mask_true.max() < net.n_classes, 'True mask indices should be in [0, n_classes['
                    # convert to one-hot format
                    mask_true_dice = F.one_hot(mask_true, net.n_classes).permute(0, 3, 1, 2).float()
                    mask_pred_dice = F.one_hot(mask_pred.argmax(dim=1), net.n_classes).permute(0, 3, 1, 2).float()
                    # compute the Dice score, ignoring background
                    dice_score += multiclass_dice_coeff(mask_pred_dice[:, 1:], mask_true_dice[:, 1:], reduce_batch_first=False)
                    iou += iou_score(mask_pred_dice[:, 1:], mask_true_dice[:, 1:])

                    #######################surface loss
                    celoss_map = pixel_wise_ce_loss(mask_pred, mask_true, 2)
                    celoss_map = celoss_map[:,1,:,:].squeeze()
                    # masks_pred_copy_2 = mask_pred[:,1,:,:].squeeze()
                    distance_maps = torch.tensor([generate_distance_map(mask.cpu().numpy()) for mask in mask_true], dtype=torch.float32)
                    
                    distance_maps = distance_maps.to(device)  # Ensure distance_maps is on the same device as your model
                    # Calculate loss
                    # print(masks_pred_copy_2.shape)
                    # print(distance_maps.shape)
                    s_loss += surface_loss(celoss_map, distance_maps)
                    ##################################

            #print(dice_score)

    net.train()
    # print(dice_score)
    # return dice_score / max(num_val_batches, 1),s_loss / max(num_val_batches, 1)
    return dice_score / max(num_val_batches, 1),iou / max(num_val_batches, 1)
    # max(num_val_batches, 1),image[0],mask_true.argmax(dim=1)[0],mask_pred.argmax(dim=1)[0]


def pixel_wise_ce_loss(logits, targets, num_classes):
    """
    Calculate pixel-wise cross-entropy loss.
    
    Args:
    - logits (torch.Tensor): Raw model predictions of shape [N, C, H, W].
    - targets (torch.Tensor): Ground truth labels of shape [N, H, W], with class indices 0 to C-1.
    - num_classes (int): Number of classes.
    
    Returns:
    - torch.Tensor: The pixel-wise CE loss of shape [N, C, H, W].
    """
    # Convert logits to probabilities
    probs = F.softmax(logits, dim=1)
    
    # Convert targets to one-hot encoding
    targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    
    # Calculate pixel-wise CE loss
    pixel_wise_loss = -targets_one_hot * torch.log(probs + 1e-8)  # Adding a small value to avoid log(0)
    
    return pixel_wise_loss

def generate_distance_map(mask):
    """
    Generate a distance map for a binary segmentation mask.
    
    Args:
    - mask (np.array): A binary segmentation mask.
    
    Returns:
    - np.array: A distance map of the mask.
    """
    distance_maps = scipy.ndimage.distance_transform_edt(1 - mask) + scipy.ndimage.distance_transform_edt(mask)
    out = (distance_maps-np.min(distance_maps))/(np.max(distance_maps)-np.min(distance_maps))
    return abs(1-out)
    
def surface_loss(preds, distance_maps):
    """
    Calculate the surface loss between predictions and distance maps.
    
    Args:
    - preds (torch.Tensor): The predicted segmentation masks.
    - distance_maps (torch.Tensor): The distance maps for the ground truth masks.
    
    Returns:
    - torch.Tensor: The calculated surface loss.
    """
    assert preds.shape == distance_maps.shape, "Predictions and distance maps must have the same shape"
    
    # Ensure the predictions are in the range [0, 1]
    # preds = torch.sigmoid(preds)
    
    # Calculate the surface loss
    loss = torch.mean(preds * distance_maps)
    
    return loss