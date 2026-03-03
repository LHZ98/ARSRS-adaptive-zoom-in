import torch
import numpy as np
import scipy.ndimage

def generate_distance_map(mask):
    """
    Generate a distance map for a binary segmentation mask.
    
    Args:
    - mask (np.array): A binary segmentation mask.
    
    Returns:
    - np.array: A distance map of the mask.
    """
    return scipy.ndimage.distance_transform_edt(1 - mask) + scipy.ndimage.distance_transform_edt(mask)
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
    preds = torch.sigmoid(preds)
    
    # Calculate the surface loss
    loss = torch.mean(preds * distance_maps)
    
    return loss
