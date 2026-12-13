%% Breast Cancer Wisconsin (Diagnostic) - SVM Classification
% Linear SVM & RBF (Gaussian) SVM
% Final, stable and assignment-ready version

clear; clc; close all;
fprintf('SVM Breast Cancer Classification Basladi\n');

%% =======================
% 1. VERİYİ OKU
% =======================
dataFile = "wdbc.data";   % Aynı klasörde olmalı

opts = detectImportOptions(dataFile,'FileType','text');
opts.VariableTypes{2} = 'char';   % Diagnosis (M/B)
data = readtable(dataFile, opts);

% Özellikler ve etiketler
X = data{:,3:end};     % 30 sayısal özellik
labels = data{:,2};   % M / B

%% =======================
% 2. ETİKETLERİ AYARLA
% M -> +1 , B -> -1
% =======================
y = zeros(size(labels));
y(strcmp(labels,'M')) = 1;
y(strcmp(labels,'B')) = -1;

%% =======================
% 3. TRAIN / TEST BÖLME
% %70 eğitim, %30 test
% =======================
cv = cvpartition(y,'HoldOut',0.3);
Xtrain = X(training(cv),:);
Xtest  = X(test(cv),:);
ytrain = y(training(cv));
ytest  = y(test(cv));

%% =======================
% 4. Z-SCORE NORMALİZASYON
% =======================
mu = mean(Xtrain);
sigma = std(Xtrain);

Xtrain = (Xtrain - mu) ./ sigma;
Xtest  = (Xtest  - mu) ./ sigma;

%% =======================
% 5. LINEAR SVM
% =======================
svm_linear = fitcsvm(Xtrain, ytrain, ...
    'KernelFunction','linear', ...
    'Standardize',false, ...
    'IterationLimit',1000);

[ypred_train_lin, score_train_lin] = predict(svm_linear, Xtrain);
[ypred_test_lin,  score_test_lin]  = predict(svm_linear, Xtest);

%% =======================
% 6. RBF (GAUSS) SVM - MANUEL AYAR
% =======================
svm_rbf = fitcsvm(Xtrain, ytrain, ...
    'KernelFunction','rbf', ...
    'BoxConstraint',1, ...
    'KernelScale','auto', ...
    'Standardize',false, ...
    'IterationLimit',1000);

[ypred_train_rbf, score_train_rbf] = predict(svm_rbf, Xtrain);
[ypred_test_rbf,  score_test_rbf]  = predict(svm_rbf, Xtest);

%% =======================
% 7. METRİK FONKSİYONU
% =======================
calc_metrics = @(ytrue,ypred) struct( ...
    'Accuracy',  mean(ytrue==ypred), ...
    'Precision', sum((ypred==1)&(ytrue==1)) / max(sum(ypred==1),1), ...
    'Recall',    sum((ypred==1)&(ytrue==1)) / max(sum(ytrue==1),1), ...
    'F1',        2 * sum((ypred==1)&(ytrue==1)) / max(sum(ypred==1)+sum(ytrue==1),1) ...
);

%% =======================
% 8. SONUÇLARI YAZDIR
% =======================
lin = calc_metrics(ytest, ypred_test_lin);
rbf = calc_metrics(ytest, ypred_test_rbf);

fprintf('\n=== LINEAR SVM ===\n');
fprintf('Accuracy  : %.4f\n', lin.Accuracy);
fprintf('Precision : %.4f\n', lin.Precision);
fprintf('Recall    : %.4f\n', lin.Recall);
fprintf('F1-Score  : %.4f\n', lin.F1);

fprintf('\n=== RBF SVM ===\n');
fprintf('Accuracy  : %.4f\n', rbf.Accuracy);
fprintf('Precision : %.4f\n', rbf.Precision);
fprintf('Recall    : %.4f\n', rbf.Recall);
fprintf('F1-Score  : %.4f\n', rbf.F1);

%% =======================
% 9. CONFUSION MATRICES
% =======================
figure; confusionchart(ytrain, ypred_train_lin);
title('Linear SVM - Train');
saveas(gcf,'confusion_matrix_linear_train.png');

figure; confusionchart(ytest, ypred_test_lin);
title('Linear SVM - Test');
saveas(gcf,'confusion_matrix_linear_test.png');

figure; confusionchart(ytrain, ypred_train_rbf);
title('RBF SVM - Train');
saveas(gcf,'confusion_matrix_rbf_train.png');

figure; confusionchart(ytest, ypred_test_rbf);
title('RBF SVM - Test');
saveas(gcf,'confusion_matrix_rbf_test.png');

%% =======================
% 10. ROC & AUC
% =======================
[Xl,Yl,~,AUCl] = perfcurve(ytest, score_test_lin(:,2), 1);
figure;
plot(Xl,Yl,'LineWidth',2);
title(['Linear SVM ROC (AUC = ',num2str(AUCl,'%.4f'),')']);
xlabel('False Positive Rate'); ylabel('True Positive Rate');
grid on;
saveas(gcf,'roc_curve_linear.png');

[Xr,Yr,~,AUCr] = perfcurve(ytest, score_test_rbf(:,2), 1);
figure;
plot(Xr,Yr,'LineWidth',2);
title(['RBF SVM ROC (AUC = ',num2str(AUCr,'%.4f'),')']);
xlabel('False Positive Rate'); ylabel('True Positive Rate');
grid on;
saveas(gcf,'roc_curve_rbf.png');

fprintf('\n=== TÜM İŞLEMLER TAMAMLANDI ===\n');

