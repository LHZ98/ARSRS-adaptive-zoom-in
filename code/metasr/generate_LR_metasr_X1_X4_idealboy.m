%%provided by idealboy, https://github.com/idealboy/Meta-SR-Pytorch/edit/master/prepare_dataset/generate_LR_metasr_X1_X4_mt.m

%% settings
%setValidation = '5';
%path_save = ['Z:\OCTFullDataCross' setValidation 'Test'];
%path_src = {['\\10.115.105.165\i\TMI\1over100\fivefold\set' setValidation '\test\2.5'], ['\\10.115.105.165\i\TMI\1over100\fivefold\set' setValidation '\test\3.5'], ['\\10.115.105.165\i\TMI\1over100\fivefold\set' setValidation '\test\4.5']};
path_save = ['C:\Users\OCT\Desktop\ObjDect\downsample'];
%path_src = {['C:\Users\OCT\Desktop\histologymatching\testset\2'], ['C:\Users\OCT\Desktop\histologymatching\testset\3'], ['C:\Users\OCT\Desktop\histologymatching\testset\4']};
path_src = {['C:\Users\OCT\Desktop\ObjDect\4']};
ext               =  {'*.png'};
%scales = [2,3,4];
scales = 4;
for numPaths = 1: length(path_src)
    filepaths           =  [];
    for i = 1 : length(ext)
        filepaths = cat(1,filepaths, dir(fullfile(path_src{numPaths}, ext{i})));
    end
    nb_im = length(filepaths);
    
    DIV2K_HR = [];
    for idx_im = 1:nb_im
        fprintf('Read HR :%d\n', idx_im);
        ImHR = imread(fullfile(path_src{numPaths}, filepaths(idx_im).name));
        DIV2K_HR{idx_im} = ImHR;
    end
    
    FolderLR_bicubic = fullfile(path_save,'LR_bicubic')
    
    if ~exist(FolderLR_bicubic)
        mkdir(FolderLR_bicubic)
    end
    
    %% generate and save LR via imresize() with Bicubic
    %scales2 = 1:1:4;
    scales2 = 1:1:1;
    scale_num2 = length(scales2);
    %% look at the original source code, when applying parfor on outter loop, the large variable 'DIV2K_HR' wiil be
    %% passed to each workers, and it will be very very slow just for start up the parfor.
    
    %% we just exchange the original outter-loop and inner-loop,
    %% so that, when applying parfor on current inner-loop('parfor i = 2:1:scale_num'),
    %% it will not cause a heavy load to each workers when passing the shared variable,(image = ImHR;)
    %% and, now, for each image, all the resized images (with diffrent scale) will be processed parallelly(speed up)
    
    for IdxIm = 1:nb_im
        fprintf('IdxIm=%d\n', IdxIm);
        ImHR = DIV2K_HR{IdxIm};
        
        parfor j = 1:1:scale_num2
            image = ImHR;
            scale = scales(numPaths);
            scale2 = scales2(j);
            FolderLR = fullfile(path_save,'LR_bicubic', sprintf('noiseX%.2fsrX%.2f',scale, scale2));
            
            if ~exist(FolderLR, 'dir')
                mkdir(FolderLR)
            end
            
            [h,w,n]=size(image);
            if mod(h,2) ~= 0
                h = h - 4;
            end
            if mod(w,2) ~= 0
                w = w - 4;
            end
            image =image(1:h,1:w,:);
            %resize images
            image= imresize(image, 1/scale2, 'bicubic');
            %image = imnoise(image, 'gaussian', 0, (scale*5)^2/255^2)
            % name image
            fileName = filepaths(IdxIm).name
            NameLR = fullfile(FolderLR, fileName);
            % save image
            imwrite(image(1:512,200:200+1023,:), NameLR, 'png');
        end
        
    end
end

