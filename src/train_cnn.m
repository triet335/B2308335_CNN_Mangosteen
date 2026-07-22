%% ========================================================================
%% ĐỒ ÁN CUỐI KỲ MÔN HỌC: MẠNG NƠ-RON NHÂN TẠO (CT384)
%% Đề tài: Xây dựng mô hình mạng CNN phân loại độ chín măng cụt trực tiếp từ hình ảnh
%% Sinh viên thực hiện: Lê Minh Triết - MSSV: B2308335
%% Cấu trúc mô hình: Đã tinh chỉnh sang 3 lớp theo yêu cầu Logistics của Giáo viên
%% ========================================================================
clear; clc; close all;

%% ------------------------------------------------------------------------
%% MỤC 1: CẤU HÌNH ĐƯỜNG DẪN HỆ THỐNG VÀ KHỞI TẠO
%% ------------------------------------------------------------------------
exportFolder = 'D:\Document\Mang_noron\DOAN\Ket_Qua_Do_An_5';
baseDatasetPath = 'D:\Document\Mang_noron\DOAN\dataset\phanloai'; 
if ~exist(exportFolder, 'dir'), mkdir(exportFolder); end

%% ------------------------------------------------------------------------
%% MỤC 2: TIÊU CHÍ 2 (TC2) - ĐỌC VÀ CHIA TẬP DỮ LIỆU THỐNG KÊ
%% ------------------------------------------------------------------------
fprintf('>>> Đang quét thư mục dữ liệu 3 lớp từ thư mục phanloai...\n');

% Đã sửa lỗi biến datasetPath -> baseDatasetPath
imds = imageDatastore(baseDatasetPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Thống kê tổng quan dữ liệu
labelCount = countEachLabel(imds);
Lop_Do_Chin = string(labelCount.Label);
So_Luong_Qua = labelCount.Count;
Tong_So_Mau = sum(So_Luong_Qua);
Ty_Le_Phan_Tram = round((So_Luong_Qua / Tong_So_Mau) * 100, 1);

SummaryTable = table(Lop_Do_Chin, So_Luong_Qua, Ty_Le_Phan_Tram, ...
    'VariableNames', {'Lop_Do_Chin', 'So_Luong_Qua', 'Ty_Le_Phan_Tram_Percent'});
TotalRow = table("Tổng cộng", Tong_So_Mau, 100.0, ...
    'VariableNames', {'Lop_Do_Chin', 'So_Luong_Qua', 'Ty_Le_Phan_Tram_Percent'});
SummaryTable = [SummaryTable; TotalRow];

% Xuất file Excel thống kê số mẫu
excelSamplePath = fullfile(exportFolder, '1_Thong_Ke_Mau_TC2.xlsx');
writetable(SummaryTable, excelSamplePath);
disp('--- BẢNG PHÂN BỐ DỮ LIỆU ĐẦU VÀO THỰC TẾ ---');
disp(SummaryTable);

% CHIA DỮ LIỆU TỰ ĐỘNG: 70% Train, 15% Validation, 15% Test
[imdsTrain, imdsValid, imdsTest] = splitEachLabel(imds, 0.7, 0.15, 0.15, 'randomized');

%% ------------------------------------------------------------------------
%% MỤC 3: CHUẨN HÓA KÍCH THƯỚC ẢNH ĐẦU VÀO ĐỒNG BỘ [224 224]
%% ------------------------------------------------------------------------
imageSize = [224 224 3]; 
augimdsTrain = augmentedImageDatastore(imageSize, imdsTrain);
augimdsValid = augmentedImageDatastore(imageSize, imdsValid);
augimdsTest  = augmentedImageDatastore(imageSize, imdsTest);

%% ------------------------------------------------------------------------
%% MỤC 4: TIÊU CHÍ 3 (TC3) - THIẾT KẾ KIẾN TRÚC MẠNG CNN 4 KHỐI
%% ------------------------------------------------------------------------
layers = [
    imageInputLayer(imageSize, 'Name', 'Input_Layer')
    
    % Khối tích chập 1
    convolution2dLayer(3, 14, 'Padding', 'same', 'Name', 'Conv_1') 
    batchNormalizationLayer('Name', 'BatchNorm_1')
    reluLayer('Name', 'ReLU_1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'MaxPool_1') 
    
    % Khối tích chập 2
    convolution2dLayer(3, 28, 'Padding', 'same', 'Name', 'Conv_2')
    batchNormalizationLayer('Name', 'BatchNorm_2')
    reluLayer('Name', 'ReLU_2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'MaxPool_2') 
    
    % Khối tích chập 3
    convolution2dLayer(3, 56, 'Padding', 'same', 'Name', 'Conv_3')
    batchNormalizationLayer('Name', 'BatchNorm_3')
    reluLayer('Name', 'ReLU_3')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'MaxPool_3')
    
    % Khối tích chập 4
    convolution2dLayer(3, 112, 'Padding', 'same', 'Name', 'Conv_4')
    batchNormalizationLayer('Name', 'BatchNorm_4')
    reluLayer('Name', 'ReLU_4')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'MaxPool_4')
    
    % Tầng kết nối đầy đủ tinh chỉnh về 3 lớp ngõ ra
    fullyConnectedLayer(3, 'Name', 'FullyConnected_Out') 
    softmaxLayer('Name', 'Softmax_Probability')          
    classificationLayer('Name', 'Output_Classification')  
];

%% ------------------------------------------------------------------------
%% MỤC 5: CẤU HÌNH THAM SỐ VÀ TIẾN HÀNH HUẤN LUYỆN
%% ------------------------------------------------------------------------
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.01, ...       
    'MaxEpochs', 20, ...                
    'MiniBatchSize', 64, ...            
    'Shuffle', 'every-epoch', ...       
    'ValidationData', augimdsValid, ...  % Đã sửa: Dùng augimdsValid thay cho augimdsTest
    'ValidationFrequency', 5, ...
    'ExecutionEnvironment', 'gpu', ...  
    'Plots', 'training-progress', ...   
    'Verbose', false);

fprintf('\n>>> Đang khởi chạy quy trình huấn luyện CNN trên GPU NVIDIA...\n');
[net, info] = trainNetwork(augimdsTrain, layers, options);

% Dự đoán nhãn lớp trên tập kiểm thử độc lập (Test Set)
predictedLabels = classify(net, augimdsTest);
trueLabels = imdsTest.Labels;
accuracy = sum(predictedLabels == trueLabels) / numel(trueLabels);
fprintf('>>> Độ chính xác phân loại toàn cục trên tập Test: %.2f%%\n', accuracy * 100);

% Đóng gói và lưu trữ trọng số mô hình
modelPath = fullfile(exportFolder, 'model_mangcut_92pt.mat');
save(modelPath, 'net');

%% ------------------------------------------------------------------------
%% MỤC 6: TRÍCH XUẤT LỊCH SỬ HUẤN LUYỆN (GỌN GÀNG - 1 HÀNG / 1 EPOCH)
%% ------------------------------------------------------------------------
valIdx = ~isnan(info.ValidationAccuracy);
allTrainAcc = info.TrainingAccuracy(valIdx)';
allTrainLoss = info.TrainingLoss(valIdx)';
allValAcc = info.ValidationAccuracy(valIdx)';
allValLoss = info.ValidationLoss(valIdx)';
allIters = find(valIdx)';

stepsPerEpoch = ceil(numel(imdsTrain.Files) / 64);
allEpochs = ceil(allIters / stepsPerEpoch);

% Lọc lấy chỉ số của bước cuối cùng trong mỗi Epoch
[~, uniqueEpochIdx] = unique(allEpochs, 'last');

Epochs = allEpochs(uniqueEpochIdx);
Iterations = allIters(uniqueEpochIdx);
Training_Accuracy = round(allTrainAcc(uniqueEpochIdx), 1);
Training_Loss = round(allTrainLoss(uniqueEpochIdx), 2);
Validation_Accuracy = round(allValAcc(uniqueEpochIdx), 2);
Validation_Loss = round(allValLoss(uniqueEpochIdx), 2);

HistoryTable = table(Epochs, Iterations, Training_Accuracy, Training_Loss, Validation_Accuracy, Validation_Loss);
excelHistoryPath = fullfile(exportFolder, 'Bang_Lich_Su_Huon_Luyen.xlsx');
writetable(HistoryTable, excelHistoryPath);

%% ------------------------------------------------------------------------
%% MỤC 7: XUẤT ĐỒ THỊ CONFUSION MATRIX
%% ------------------------------------------------------------------------
figConfusion = figure('Name', 'Confusion Matrix', 'Visible', 'off');
confusionchart(trueLabels, predictedLabels, ...
    'Title', 'Ma trận nhầm lẫn phân loại độ chín Măng cụt (3 Phân lớp)', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');
saveas(figConfusion, fullfile(exportFolder, '2_Confusion_Matrix.png')); 
close(figConfusion);

%% ------------------------------------------------------------------------
%% MỤC 8: TIÊU CHÍ 4 (TC4) - TRÍCH XUẤT ĐẶC TRƯNG VÀ PHÂN TÍCH PCA
%% ------------------------------------------------------------------------
fprintf('>>> Đang trích xuất đặc trưng tầng Fully Connected và tính toán không gian PCA...\n');
featuresTest = activations(net, augimdsTest, 'FullyConnected_Out', 'OutputAs', 'rows');

[~, score] = pca(featuresTest);
PC1 = score(:, 1); 
PC2 = score(:, 2); 
if size(score, 2) >= 3
    PC3 = score(:, 3);
else
    PC3 = zeros(size(score, 1), 1);
end

classNames = categories(trueLabels);
colors = [0.0, 0.8, 0.0; 0.9, 0.5, 0.0; 0.4, 0.0, 0.4];

figPCA = figure('Name', 'PCA Analysis', 'Position', [100, 100, 1000, 800], 'Visible', 'off');

% Đồ thị 3D không gian đặc trưng
subplot(2,2,1); hold on;
for idx = 1:numel(classNames)
    classIdx = (trueLabels == classNames{idx});
    scatter3(PC1(classIdx), PC2(classIdx), PC3(classIdx), 30, colors(idx, :), 'filled', 'MarkerEdgeColor', 'k');
end
grid on; view(3); xlabel('PC1'); ylabel('PC2'); zlabel('PC3'); 
title('(a) Không gian đặc trưng hình khối 3D'); legend(classNames, 'Location', 'best');

% Các mặt phẳng 2D đối chứng
subplot(2,2,2); hold on;
for idx = 1:numel(classNames)
    classIdx = (trueLabels == classNames{idx});
    scatter(PC1(classIdx), PC2(classIdx), 30, colors(idx, :), 'filled', 'MarkerEdgeColor', 'k');
end
grid on; xlabel('PC1'); ylabel('PC2'); title('(b) Đối chứng mặt phẳng PC1 vs PC2');

subplot(2,2,3); hold on;
for idx = 1:numel(classNames)
    classIdx = (trueLabels == classNames{idx});
    scatter(PC2(classIdx), PC3(classIdx), 30, colors(idx, :), 'filled', 'MarkerEdgeColor', 'k');
end
grid on; xlabel('PC2'); ylabel('PC3'); title('(c) Đối chứng mặt phẳng PC2 vs PC3');

subplot(2,2,4); hold on;
for idx = 1:numel(classNames)
    classIdx = (trueLabels == classNames{idx});
    scatter(PC1(classIdx), PC3(classIdx), 30, colors(idx, :), 'filled', 'MarkerEdgeColor', 'k');
end
grid on; xlabel('PC1'); ylabel('PC3'); title('(d) Đối chứng mặt phẳng PC1 vs PC3');

saveas(figPCA, fullfile(exportFolder, '3_PCA_Analysis.png')); 
close(figPCA);

%% ------------------------------------------------------------------------
%% MỤC 9: TRỰC QUAN HÓA DỰ ĐOÁN THỰC TẾ
%% ------------------------------------------------------------------------
figPredict = figure('Name', 'Predict Result', 'Visible', 'off');
numImagesToDisplay = 4; 
randIndices = randperm(numel(imdsTest.Files), numImagesToDisplay);

for i = 1:numImagesToDisplay
    idx = randIndices(i); 
    [img, ~] = readimage(imdsTest, idx); 
    predLabel = predictedLabels(idx); 
    actualLabel = trueLabels(idx);
    
    subplot(2, 2, i); 
    imshow(img); 
    
    if predLabel == actualLabel
        textColor = 'green'; 
    else
        textColor = 'red'; 
    end
    title({['Thực tế: ' strrep(char(actualLabel), '_', ' ')], ...
           ['CNN đoán: ' strrep(char(predLabel), '_', ' ')]}, 'Color', textColor, 'FontWeight', 'bold');
end

saveas(figPredict, fullfile(exportFolder, '4_Du_Doan_Thuc_Te.png')); 
close(figPredict);

fprintf('\n>>> QUÁ TRÌNH HUẤN LUYỆN, ĐÁNH GIÁ VÀ ĐÓNG GÓI SỐ LIỆU ĐÃ HOÀN TẤT THÀNH CÔNG! <<<\n');