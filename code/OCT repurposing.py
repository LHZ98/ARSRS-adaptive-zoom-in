# Converted from OCT repurposing.ipynb

# class_id center_x center_y width height
import os
import cv2
from pathlib import Path
import tqdm
import json
import numpy as np

seg_txt = '../data/data4to1/json_seg/test'
anno_file_list = [f for f in os.listdir(seg_txt) if f.endswith('json')]
save_folder = '../data/data4to1/txt_box/test'


if not os.path.isdir(save_folder):
    p = Path(save_folder)
    p.mkdir(parents=True, exist_ok=True)


anno_file_list

define_dict = {'plaque':0}

for anno_file in tqdm.tqdm(anno_file_list):
    file_name = os.path.basename(anno_file)
    annotate = json.load(open(os.path.join(seg_txt,anno_file)))

    h = annotate["imageHeight"]
    w = annotate["imageWidth"]

    if len(annotate["shapes"]):
        with open(os.path.join(save_folder,file_name.replace('json','txt')),'w') as wf:
            for idx,i in enumerate(annotate["shapes"]):
                x =[]
                y =[]
                out_seg = []
                poly_points =[]
                
                width_min = float('inf')
                width_max = float('-inf')
                height_min = float('inf')
                height_max = float('-inf')
                
                for j in i['points']:
                    width_min = min(j[0],width_min)
                    width_max = max(j[0],width_max)
                    height_min = min(j[1],height_min)
                    height_max = max(j[1],height_max)
                
                center_x = np.mean([width_min,width_max])
                center_y = np.mean([height_min,height_max])
                width = width_max-width_min
                height = height_max-height_min
                
                out_seg.append(center_x/w)
                out_seg.append(center_y/h)
                out_seg.append(width/w)
                out_seg.append(height/h)

                x = np.array(x)
                y = np.array(y) 
                line = str(define_dict[i['label']])

                for coord in out_seg:
                    line += ' ' + str(coord)
                    
                wf.write(line)
                wf.write('\n')
