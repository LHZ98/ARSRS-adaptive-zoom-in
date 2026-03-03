# Converted from Step5-Superresolution.ipynb

cd metasr

****************
run this in shell
conda activate adpsr
****************

metasr train
python main.py --model metarcan --save metarcan_skin --epochs 1000 --data_train SkinCross2Train --data_test SkinCross2Test --scale '1' --scale2 '2+3+4' --batch_size 16 --n_threads 1 --n_GPUs 1 --n_colors 3 --data_range '1-1023/1-256' --patch_size 32
python main.py --model metarcan --save metarcan_brain --epochs 1000 --data_train BrainCross1Train --data_test BrainCross1Test --scale '1' --scale2 '2+3+4' --batch_size 16 --n_threads 1 --n_GPUs 1 --n_colors 3 --data_range '1-1103/1-270' --patch_size 32
python main.py --model metarcan --save metarcan_busi --epochs 1000 --data_train BUSICross1Train --data_test BUSICross1Test --scale '1' --scale2 '2+3+4' --batch_size 16 --n_threads 1 --n_GPUs 1 --n_colors 1 --data_range '1-424/1-106' --patch_size 32
metasr test
python main.py --model metarcan --save metarcan_skin_test --save_results --data_test SkinCross1Test --pre_train ./experiment/metarcan_skin/model/model_800.pt --scale '1' --scale2 '4' --test_only --n_GPUs 1 --n_color 3 --data_range '1-1023/1-256' --patch_size 32
python main.py --model metarcan --save metarcan_brain_test --save_results --data_test BrainCross1Test --pre_train ./experiment/metarcan_brain/model/model_1000.pt --scale '1' --scale2 '4' --test_only --n_GPUs 1 --n_color 3 --data_range '1-1103/1-270' 
python main.py --model metarcan --save metarcan_busi_test_2 --save_results --data_test BUSICross1Test --pre_train ./experiment/metarcan_busi/model/model_800.pt --scale '1' --scale2 '4' --test_only --n_GPUs 1 --n_color 1 --data_range '1-424/1-106'
********************

use util files to prepare the arbitrary scale up factor for different detected regions
*************
utils - split folders for different adap zoom in factor.py
******************
to make the detected regions to different scale up factor folder for the use in metasr inference stage
*********************
and also generate script for sr, save the output to a .sh

in the case you can not directly run the .sh, it is very likely you have some format error, 
run the following scripts in shell  to  make your .sh runable, replace ?? with your saved .sh name

chmod +x ??.sh
dos2unix ??.sh
sh ??.sh
