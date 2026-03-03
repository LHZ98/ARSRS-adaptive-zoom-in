import os
import math
import cv2
import numpy as np

from PIL import Image

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in ['.png', '.jpg'])

def calc_psnr(sr, hr, scale, rgb_range, benchmark=False):
    diff = (sr - hr) 
    if benchmark:
        shave = scale
        if diff.size(1) > 1:
            diff = diff.sum(dim=1, keepdim=True) # transfer r, g, b to Y channel
    else:
        shave = scale + 6
    shave = math.ceil(shave)
    valid = diff
    mse = pow(valid,2).mean()
    return -10 * math.log10(mse)

def calc_ssim(img1, img2, scale=2, benchmark=False):
    '''calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 1]
    '''
    img1 = np.round(img1 * 255)
    img2 = np.round(img2 * 255)
    if benchmark:
        border = math.ceil(scale)
    else:
        border = math.ceil(scale)+6
  
    img1 = np.transpose(img1,(1,0))
    img2 = np.transpose(img2,(1,0))
    
    img1_y = img1 
    img2_y = img2
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    h, w = img1.shape[:2]
    img1_y = img1_y[border:h-border, border:w-border]
    img2_y = img2_y[border:h-border, border:w-border]

    if img1_y.ndim == 2:
        return ssim(img1_y, img2_y)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1, img2))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

RootpathHR = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/metasr/SkinCross1Test/HR'
RootpathGenerate = '/media/yuganlab/easystore1/projects collection/4adaptivesr/code/metasr/experiment/metarcan_skin_single3_cross1_test_XL/results'

generatedImage = ['CrossPlatformX3RDNGANNoFreqFold']
crossfold = ['1']

psnrFull = []
ssimFull = []

for _ in generatedImage:
    for _ in crossfold:
            eval_acc_ssim = 0
            eval_acc = 0
            
            dataReferanceDir = RootpathHR
            generatedImgDir = RootpathGenerate

            refShort_filenames = [x for x in os.listdir(dataReferanceDir) if is_image_file(x)]
            #print(refShort_filenames)
            ref_filenames = [''.join([dataReferanceDir, '/',x]) for x in os.listdir(dataReferanceDir) if is_image_file(x)]
            sr_filenames = [''.join([generatedImgDir, '/',x]) for x in os.listdir(generatedImgDir) if is_image_file(x)]
            #print(sr_filenames)
            refShort_filenames = [x for x in os.listdir(dataReferanceDir) if is_image_file(x)]
            srShort_filenames = [x for x in os.listdir(generatedImgDir) if is_image_file(x)]
            #print(refShort_filenames[0])
            #print(srShort_filenames[0])
            #if len(ref_filenames) == len(sr_filenames):
            if True:
                counter = 0
                for i in range(len(ref_filenames)):
                    for j in range(len(sr_filenames)):
                        #print(refShort_filenames[i])
                        #print(srShort_filenames[j])

                        if refShort_filenames[i][:-4] == srShort_filenames[j][:-24]:
                            counter += 1
                            #print(sr_filenames[j])
                            #print(ref_filenames[i])
                            sr = np.array(Image.open(sr_filenames[j]).convert('L')) / 255
                            hr = np.array(Image.open(ref_filenames[i]).convert('L')) / 255

                            #sr = sr[:, 128:640]
                            #hr = hr[:, 128:640]
                            
                            #print(hr.shape)
                            H_h,W_h = hr.shape
                            H, W = sr.shape
                            
                            if H_h != H or W_h != W:
                                #sr = cv2.resize(sr, (W_h,H_h), interpolation=cv2.INTER_NEAREST)
                                hr = hr[:H, :W]
                            eval_acc += calc_psnr(
                                sr, hr, 4, 1,
                                benchmark=False
                            )
                            
                            eval_acc_ssim += calc_ssim(                                      
                                sr, hr, 4,
                                benchmark=False
                            )
                            
                psnrFull.append(eval_acc / counter)
                ssimFull.append(eval_acc_ssim / counter)
                print(counter)
                print(eval_acc_ssim / counter)
                print(eval_acc / counter)
            else:
                print('Wrong!')
                print(genImage)
                print(fold)
 
