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
from utils.focal_loss import FocalLoss
pathhere = os.getcwd()
two_up = Path(pathhere).resolve().parents[1]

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
    dir_img = os.path.join(two_up,'data',datatype,'images/train/')
    dir_mask = os.path.join(two_up,'data',datatype,'labels/train/')
    dir_img2 = os.path.join(two_up,'data',datatype,'images/test/')
    dir_mask2 = os.path.join(two_up,'data',datatype,'labels/test/')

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
    loader_args = dict(batch_size=batch_size, num_workers=1, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=True, **loader_args)

    # (Initialize logging)
    os.environ["WANDB_API_KEY"] = '6ab4e7dc05536a32bd141b412b981d68257a462f'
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
    #optimizer = optim.Adam(model.parameters(),lr=learning_rate) ####brain
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5)  # goal: maximize Dice score
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)
    criterion = nn.CrossEntropyLoss() if model.n_classes > 1 else nn.BCEWithLogitsLoss()
    focal_loss = FocalLoss()

    np_array = np.array([0,1])
    pos_weight = torch.from_numpy(np_array)
    pos_weight = pos_weight.to(device=device)
    criterion2 = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    global_step = 0

    # 5. Begin training
    for epoch in range(1, epochs + 1):
        # scheduler.step()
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

                        val_score = evaluate(model, val_loader, device, amp)

                        logging.info('Validation Dice score: {}'.format(val_score))

        if save_checkpoint and epoch%5==0 :
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(dir_checkpoint / 'checkpoint_epoch{}.pth'.format(epoch)))
            logging.info(f'Checkpoint {epoch} saved!')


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
    parser.add_argument('--dir_save', '-dir', type=str, default='./checkpoints/', help='Load model from a .pth file')
    parser.add_argument('--model', '-m', type=str, default='UNet_New', help='Load model from a .pth file')
    parser.add_argument('--datatype', '-datatype', type=str, default='skinISBI2016/lr_resize256')
    parser.add_argument('--n_channels', '-ch', type=int, default=3, help='Number of channels of input images')

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    dir_checkpoint = Path(args.dir_save)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    # os.environ["CUDA_VISIBLE_DEVICES"]="1"
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    # Change here to adapt to your data
    # n_channels=3 for RGB images
    # n_classes is the number of probabilities you want to get per pixel
    if args.model == 'UNet':
        model = UNet(n_channels=args.n_channels, n_classes=args.classes, bilinear=args.bilinear)
    elif args.model == 'UNet_New':
        model = Unet_cross_scale_transformer(n_channels=1, n_classes=args.classes, bilinear=args.bilinear)


    model = model.to(memory_format=torch.channels_last)

    logging.info(f'Network:\n'
                 f'\t{model.n_channels} input channels\n'
                 f'\t{model.n_classes} output channels (classes)\n'
                 f'\t{"Bilinear" if model.bilinear else "Transposed conv"} upscaling')

    # if args.load:
    #     state_dict = torch.load(args.load, map_location=device)
    #     del state_dict['mask_values']
    #     model.load_state_dict(state_dict)
    #     logging.info(f'Model loaded from {args.load}')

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
