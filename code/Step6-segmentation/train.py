import argparse
import logging
import os
import random
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from pathlib import Path
from torch import optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import numpy as np
import wandb
from evaluate import evaluate
from unet import UNet,Unet_cross_scale_transformer,Unet_cross_scale_transformer_nospatial,Unet_cross_scale_transformer_noself
from utils.data_loading import BasicDataset, CarvanaDataset
from utils.dice_score import dice_loss
from utils.bdyloss import surface_loss
from utils.focal_loss import FocalLoss
import torch
import numpy as np
import scipy.ndimage
from utils.dice_score import multiclass_dice_coeff

from pathlib import Path
pathhere = os.getcwd()
two_up = Path(pathhere).resolve().parents[1]

# dir_checkpoint = Path('./checkpoints/')


def train_model(
        model,
        device,
        epochs: int = 100,
        batch_size: int = 1,
        learning_rate: float = 1e-5,
        val_percent: float = 0.1,
        save_checkpoint: bool = True,
        img_scale: float = 0.5,
        amp: bool = False,
        weight_decay: float = 1e-8,
        momentum: float = 0.999,
        gradient_clipping: float = 1.0,
        datatype: str='skinISBI2016',
        ):
    # 1. Create dataset
    
    dir_img = "/media/yuganlab/ezstore1/hongshan_projects_collection/4adaptivesr/data/BUSI/small_region_lr256/images/train"
    dir_mask = "/media/yuganlab/ezstore1/hongshan_projects_collection/4adaptivesr/data/BUSI/small_region_lr256/labels/train"
    dir_img2 = "/media/yuganlab/ezstore1/hongshan_projects_collection/4adaptivesr/data/BUSI/small_region_lr256/images/test"
    dir_mask2 = "/media/yuganlab/ezstore1/hongshan_projects_collection/4adaptivesr/data/BUSI/small_region_lr256/labels/test"


    if 'brain' in datatype and 'small_region' in datatype:
        mask_suffix = ''
    elif 'brain' in datatype:
        mask_suffix = '_mask'
    elif 'skin' in datatype and 'small_region' in datatype:
        mask_suffix = ''
    elif 'skin' in datatype:
        mask_suffix = '_Segmentation'
    elif 'BUSI' in datatype and 'small_region' in datatype:
        mask_suffix = ''
    elif 'BUSI' in datatype:
        mask_suffix = '_mask'
    try:
        train_set = CarvanaDataset(dir_img, dir_mask, mask_suffix, img_scale)
        val_set = CarvanaDataset(dir_img2, dir_mask2, mask_suffix, img_scale)
    except (AssertionError, RuntimeError):
        dataset = BasicDataset(dir_img, dir_mask, img_scale)

    # 2. Split into train / validation partitions
    n_train = len(train_set)
    n_val = len(val_set)

    # 3. Create data loaders
    loader_args = dict(batch_size=batch_size, num_workers=os.cpu_count(), pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=True, **loader_args)

    # (Initialize logging)
    # Set WANDB_API_KEY in environment if using Weights & Biases logging
    experiment = wandb.init(project='U-Net', resume='allow', anonymous='must')


    logging.info(f'''Starting training:
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {learning_rate}
        Training size:   {n_train}
        Validation size: {n_val}
        Checkpoints:     {save_checkpoint}
        Device:          {device.type}
        Images scaling:  {img_scale}
        Mixed Precision: {amp}
    ''')

    # 4. Set up the optimizer, the loss, the learning rate scheduler and the loss scaling for AMP
    optimizer = optim.RMSprop(model.parameters(),
                              lr=learning_rate, weight_decay=weight_decay, momentum=momentum)
    # optimizer = optim.Adam(model.parameters(),lr=learning_rate, weight_decay=weight_decay) ####brain
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5)  # goal: maximize Dice score
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)
    criterion = nn.CrossEntropyLoss() if model.n_classes > 1 else nn.BCEWithLogitsLoss()
    # bdy_loss = SurfaceLoss()
    # focal_loss = FocalLoss()

    np_array = np.array([0,1])
    pos_weight = torch.from_numpy(np_array)
    pos_weight = pos_weight.to(device=device)
    criterion2 = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    global_step = 0


    # 5. Begin training
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        with tqdm(total=n_train, desc=f'Epoch {epoch}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                images, true_masks = batch['image'], batch['mask']

                assert images.shape[1] == model.n_channels, \
                    f'Network has been defined with {model.n_channels} input channels, ' \
                    f'but loaded images have {images.shape[1]} channels. Please check that ' \
                    'the images are loaded correctly.'

                images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                with torch.cuda.amp.autocast():
                    masks_pred = model(images)
                    if model.n_classes == 1:
                        loss = criterion(masks_pred.squeeze(1), true_masks.float())
                        loss += dice_loss(F.sigmoid(masks_pred.squeeze(1)), true_masks.float(), multiclass=False)
                    else:
                        loss = criterion(masks_pred, true_masks)

                        masks_pred_copy = F.softmax(masks_pred, dim=1)
                        masks_pred_copy = masks_pred_copy.argmax(dim = 1).squeeze()

                        # loss_dice =  dice_loss(
                        #     masks_pred_copy,
                        #     true_masks.float(), multiclass=False
                        # )

                        #################### dice loss
                        mask_true = F.one_hot(true_masks, model.n_classes).permute(0, 3, 1, 2).float()
                        mask_pred = F.one_hot(masks_pred.argmax(dim=1), model.n_classes).permute(0, 3, 1, 2).float()
                        # compute the Dice score, ignoring background
                        loss_dice = 1-multiclass_dice_coeff(mask_pred[:, 1:], mask_true[:, 1:], reduce_batch_first=False)
                        # print('dice2:',loss_dice)
                        #########################################


                        ########################## surface ce loss ########################3
                        celoss_map = pixel_wise_ce_loss(masks_pred, true_masks, 2)
                        celoss_map = celoss_map[:,1,:,:].squeeze()
                        # print('ce:',celoss_map.shape)

                        # masks_pred_copy_2 = masks_pred[:,1,:,:].squeeze()
                        # # print(masks_pred_copy_2.shape)
                        # masks_pred_copy_2 = F.sigmoid(masks_pred_copy_2)
                        distance_maps = torch.tensor([generate_distance_map(mask.cpu().numpy()) for mask in true_masks], dtype=torch.float32)
                        distance_maps = distance_maps.to(device)  # Ensure distance_maps is on the same device as your model
                        # Calculate loss
                        s_loss = surface_loss(celoss_map, distance_maps)

                        # print('s_loss:',s_loss)
                        #########################################


                        lambda1=1
                        lambda2=5
                        loss += lambda1*loss_dice
                        if epoch >=20:
                            loss += lambda2*s_loss


                        
                optimizer.zero_grad(set_to_none=True)
                grad_scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                grad_scaler.step(optimizer)
                grad_scaler.update()

                pbar.update(images.shape[0])
                global_step += 1
                epoch_loss += loss.item()

                pbar.set_postfix(**{'loss (batch)': loss.item()})

                # Evaluation round
                division_step = (n_train // (5/2 * batch_size))
                if division_step > 0:
                    if global_step % division_step == 0:
                        histograms = {}
                        for tag, value in model.named_parameters():
                            tag = tag.replace('/', '.')
                            if not (torch.isinf(value) | torch.isnan(value)).any():
                                histograms['Weights/' + tag] = wandb.Histogram(value.data.cpu())

                            if not (torch.isinf(value.grad) | torch.isnan(value.grad)).any():
                                histograms['Gradients/' + tag] = wandb.Histogram(value.grad.data.cpu())

                        val_score,val_s_loss = evaluate(model, val_loader, device, amp)
                        # scheduler.step(val_score)

                        logging.info('Validation Dice score: {}'.format(val_score))
                        logging.info('Validation Surface loss: {}'.format(val_s_loss))
                       
        if save_checkpoint and epoch%10==0 :
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(dir_checkpoint / 'checkpoint_epoch{}.pth'.format(epoch)))
            logging.info(f'Checkpoint {epoch} saved!')

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1}, Current Learning Rate: {current_lr}")

def lr_lambda(epoch):
    return 0.5 ** (epoch // 250)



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
    return abs(1-out)*np.logical_not(mask)*1
    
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
    

def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=8, help='Batch size')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=1e-5,
                        help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default=False, help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=256, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=20.0,
                        help='Percent of the data that is used as validation (0-100)')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')
    parser.add_argument('--dir_save', '-dir', type=str, default='./checkpoints_sam100_ct_phase2_cross_validation/', help='Load model from a .pth file')
    parser.add_argument('--model', '-m', type=str, default='UNet', help='Load model from a .pth file')
    parser.add_argument('--datatype', '-datatype', type=str, default='BUSI/small_region_lr256')
    parser.add_argument('--n_channels', '-ch', type=int, default=1, help='Number of channels of input images')

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    dir_checkpoint = Path(args.dir_save)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    # os.environ["CUDA_VISIBLE_DEVICES"]="1"
    device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    # Change here to adapt to your data
    # n_channels=3 for RGB images
    # n_classes is the number of probabilities you want to get per pixel
    if args.model == 'UNet':
        model = UNet(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)
    elif args.model == 'UNet_dropout':
        model = UNet_Dropout(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)
    elif args.model == 'UNet_Proposed':
        model = UNet_propose(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)
    elif args.model == 'UNet_atten':
        model = UNet_atten(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)
    elif args.model == 'UNet_transformer':
        model = Unet_cross_scale_transformer(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)
    elif args.model =='Unet_transformer_nospatial':
        model = Unet_cross_scale_transformer_nospatial(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)
    elif args.model =='Unet_transformer_noself':
        model = Unet_cross_scale_transformer_noself(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)


    model = model.to(memory_format=torch.channels_last)

    logging.info(f'Network:\n'
                 f'\t{model.n_channels} input channels\n'
                 f'\t{model.n_classes} output channels (classes)\n'
                 f'\t{"Bilinear" if model.bilinear else "Transposed conv"} upscaling')


    if args.load:
        model.load_state_dict(torch.load(args.load, map_location=device))
        logging.info(f'Model loaded from {args.load}')

    model.to(device=device)
    try:
        train_model(
            model=model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=device,
            img_scale=args.scale,
            datatype = args.datatype,
            val_percent=args.val / 100,
            amp=args.amp,
            
        )

    except KeyboardInterrupt:
        torch.save(model.state_dict(), 'INTERRUPTED.pth')
        logging.info('Saved interrupt')
        sys.exit(0)
