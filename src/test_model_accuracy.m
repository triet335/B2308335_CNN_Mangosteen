%% ========================================================================
%% SCRIPT KIỂM THỬ HÀNG LOẠT VÀ ĐÁNH GIÁ ĐỘ CHÍNH XÁC CỦA MÔ HÌNH CNN 3 LỚP
%% Sinh viên thực hiện: Lê Minh Triết - MSSV: B2308335
%% ========================================================================
clear; clc; close all;

%% 1. CẤU HÌNH ĐƯỜNG DẪN HỆ THỐNG
imgFolder = 'D:\Document\Mang_noron\DOAN\B2308335_CNN_Mangosteen\dataset\test'; 
modelPath = 'D:\Document\Mang_noron\DOAN\B2308335_CNN_Mangosteen\models\model_mangcut.mat';
exportFolder = 'D:\Document\Mang_noron\DOAN\B2308335_CNN_Mangosteen\results\test';

imageSize = [224 224 3]; 

%% 2. NẠP MÔ HÌNH VÀ QUÉT THƯ MỤC ẢNH THỰC TẾ
if ~exist(modelPath, 'file')
    error('Lỗi: Không tìm thấy file mô hình tại: %s', modelPath);
end

fprintf('>>> Đang nạp mô hình CNN 3 lớp đã huấn luyện...\n');
load(modelPath); % Nạp biến 'net' vào hệ thống

% Quét toàn bộ ảnh có trong thư mục gom chung
imdsRaw = imageDatastore(imgFolder, 'FileExtensions', {'.jpg', '.jpeg', '.png'});
totalFiles = numel(imdsRaw.Files);

if totalFiles == 0
    error('Không tìm thấy hình ảnh nào trong thư mục: %s', imgFolder);
end

%% 3. TỰ ĐỘNG TRÍCH XUẤT NHÃN THỰC TẾ TRỰC TIẾP TỪ TÊN FILE (ĐỒNG BỘ ROBOFLOW)
fprintf('>>> Đang tự động trích xuất nhãn từ tên file ảnh...\n');
allFiles = imdsRaw.Files;
trueLabelsCell = cell(totalFiles, 1);

for i = 1:totalFiles
    [~, fileName, ~] = fileparts(allFiles{i});
    
    % Thay đổi logic map nhãn khớp hoàn toàn với ClassNames của mạng đã train
    if contains(fileName, 'Chua_Chin') || contains(fileName, 'mangosteen_1')
        trueLabelsCell{i} = 'mangosteen 1';
    elseif contains(fileName, 'Chin_Vua') || contains(fileName, 'mangosteen_2')
        trueLabelsCell{i} = 'mangosteen 2';
    elseif contains(fileName, 'Chin_Qua') || contains(fileName, 'mangosteen_3')
        trueLabelsCell{i} = 'mangosteen 3';
    else
        error('File ảnh "%s" không chứa từ khóa nhãn hợp lệ!', fileName);
    end
end

% Lấy danh sách nhãn mục tiêu từ mô hình mạng để ép kiểu đồng bộ
classNamesInNet = net.Layers(end).ClassNames;
trueLabels = categorical(trueLabelsCell, classNamesInNet);

% Khởi tạo cấu trúc dữ liệu đưa vào kiểm thử
augimdsEval = augmentedImageDatastore(imageSize, imdsRaw);

%% 4. TIÊN HÀNH DỰ ĐOÁN VÀ TÍNH ĐỘ CHÍNH XÁC TOÀN CỤC
fprintf('>>> Mạng CNN đang quét và phân loại %d hình ảnh trên GPU...\n', totalFiles);
predictedLabels = classify(net, augimdsEval, 'ExecutionEnvironment', 'gpu');

% Tính toán hiệu suất chính xác (%)
correctPredictions = sum(predictedLabels == trueLabels);
accuracy = (correctPredictions / totalFiles) * 100;

fprintf('\n=========================================================\n');
fprintf('KẾT QUẢ ĐÁNH GIÁ HIỆU SUẤT MÔ HÌNH CHÍNH THỨC:\n');
fprintf(' - Tổng số hình ảnh đưa vào kiểm thử: %d quả\n', totalFiles);
fprintf(' - Số mẫu mô hình dự đoán chính xác: %d quả\n', correctPredictions);
fprintf(' >>> ĐỘ CHÍNH XÁC TOÀN CỤC CỦA MÔ HÌNH: %.2f%%\n', accuracy);
fprintf('=========================================================\n');

%% 5. VẼ VÀ XUẤT ĐỒ THỊ MA TRẬN NHẦM LẪN (CONFUSION MATRIX)
figEval = figure('Name', 'Evaluation Confusion Matrix', 'Visible', 'on');
confusionchart(trueLabels, predictedLabels, ...
    'Title', ['Ma trận nhầm lẫn đánh giá (Độ chính xác: ' num2str(round(accuracy, 2)) '%)'], ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

if ~exist(exportFolder, 'dir'), mkdir(exportFolder); end
saveas(figEval, fullfile(exportFolder, '5_Confusion_Matrix_Danh_Gia_Chung.png'));
fprintf('>>> Đã xuất đồ thị Confusion Matrix thành công tại folder kết quả.\n');