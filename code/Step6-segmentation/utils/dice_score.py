import torch
from torch import Tensor


def dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    # Average of Dice coefficient for all batches, or for a single mask
    assert input.size() == target.size()
    assert input.dim() == 3 or not reduce_batch_first

    sum_dim = (-1, -2) if input.dim() == 2 or not reduce_batch_first else (-1, -2, -3)

    inter = 2 * (input * target).sum(dim=sum_dim)
    sets_sum = input.sum(dim=sum_dim) + target.sum(dim=sum_dim)
    sets_sum = torch.where(sets_sum == 0, inter, sets_sum)

    dice = (inter + epsilon) / (sets_sum + epsilon)
    return dice.mean()

def iou_score(input: Tensor, target: Tensor):
    # Average of IoU for all batches, or for a single mask
    input =  input.flatten(0, 1)
    target = target.flatten(0, 1)
    assert input.size() == target.size()
    

    sum_dim = (-1, -2) if input.dim() == 2 else (-1, -2, -3)

    # Compute intersection: |A ∩ B|
    inter = (input * target).sum(dim=sum_dim)
    
    # Compute the sum of |A| and |B|
    input_sum = input.sum(dim=sum_dim)
    target_sum = target.sum(dim=sum_dim)
    
    # Compute union: |A ∪ B| = |A| + |B| - |A ∩ B|
    union = input_sum + target_sum - inter
    
    # Compute IoU: |A ∩ B| / |A ∪ B|
    iou = inter / union
    
    return iou.mean()

def multiclass_dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    # Average of Dice coefficient for all classes
    return dice_coeff(input.flatten(0, 1), target.flatten(0, 1), reduce_batch_first, epsilon)


def dice_loss(input: Tensor, target: Tensor, multiclass: bool = False):
    # Dice loss (objective to minimize) between 0 and 1
    fn = multiclass_dice_coeff if multiclass else dice_coeff
    return 1 - fn(input, target, reduce_batch_first=True)
