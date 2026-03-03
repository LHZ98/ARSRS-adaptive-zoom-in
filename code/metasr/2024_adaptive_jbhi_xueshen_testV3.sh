

python main.py --model metarcan --save metarcan_brain_multiple2_cross1_test_XL --save_results --data_test BrainCross1Test --pre_train ./experiment/metarcan_brain/model/model_300.pt --scale '1' --scale2 '2' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_brain_multiple3_cross1_test_XL --save_results --data_test BrainCross1Test --pre_train ./experiment/metarcan_brain/model/model_300.pt --scale '1' --scale2 '3' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_brain_multiple4_cross1_test_XL --save_results --data_test BrainCross1Test --pre_train ./experiment/metarcan_brain/model/model_100.pt --scale '1' --scale2 '4' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'



python main.py --model metarcan --save metarcan_bu_multiple2_cross1_test_XL --save_results --data_test BUSICross1Test --pre_train ./experiment/metarcan_busi/model/model_300.pt --scale '1' --scale2 '2' --batch_size 16 --test_only --n_GPUs 1 --n_color 1 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_bu_multiple3_cross1_test_XL --save_results --data_test BUSICross1Test --pre_train ./experiment/metarcan_busi/model/model_300.pt --scale '1' --scale2 '3' --batch_size 16 --test_only --n_GPUs 1 --n_color 1 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_bu_multiple4_cross1_test_XL --save_results --data_test BUSICross1Test --pre_train ./experiment/metarcan_busi/model/model_300.pt --scale '1' --scale2 '4' --batch_size 16 --test_only --n_GPUs 1 --n_color 1 --patch_size 32 --data_range '1-1023/1-256'
