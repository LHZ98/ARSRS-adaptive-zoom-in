python main.py --model metarcan --save metarcan_skin_single2_cross1_test_XL --save_results --data_test SkinCross1Test --pre_train ./experiment/metarcan_skin_single2_cross1/model/model_100.pt --scale '1' --scale2 '2' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_skin_single3_cross1_test_XL --save_results --data_test SkinCross1Test --pre_train ./experiment/metarcan_skin_single3_cross1/model/model_100.pt --scale '1' --scale2 '3' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_skin_single4_cross1_test_XL --save_results --data_test SkinCross1Test --pre_train ./experiment/metarcan_skin_single4_cross1/model/model_100.pt --scale '1' --scale2 '4' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'


python main.py --model metarcan --save metarcan_skin_multiple2_cross1_test_XL --save_results --data_test SkinCross1Test --pre_train ./experiment/metarcan_skin/model/model_300.pt --scale '1' --scale2 '2' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_skin_multiple3_cross1_test_XL --save_results --data_test SkinCross1Test --pre_train ./experiment/metarcan_skin/model/model_300.pt --scale '1' --scale2 '3' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'

python main.py --model metarcan --save metarcan_skin_multiple4_cross1_test_XL --save_results --data_test SkinCross1Test --pre_train ./experiment/metarcan_skin/model/model_300.pt --scale '1' --scale2 '4' --batch_size 16 --test_only --n_GPUs 1 --n_color 3 --patch_size 32 --data_range '1-1023/1-256'

