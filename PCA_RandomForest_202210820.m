clear; close all; clc;

% 1. 실습 데이터 생성: 총 2열, 각 열 10개
data = [
    1.4, 0.2;
    1.4, 0.2;
    1.3, 0.2;
    1.5, 0.2;
    1.4, 0.2;
    1.7, 0.4;
    1.4, 0.3;
    1.5, 0.2;
    1.4, 0.2;
    1.5, 0.1
    ];

% 2. 각 열의 평균 계산
n = size(data, 1);
mean_data = mean(data, 1);

% 3. 각 열에서 평균 빼기
X = data - mean_data;

% 4. 행렬 곱으로 공분산 행렬 계산
% X': 2x10, X: 10x2 -> 결과: 2x2
C = (X' * X) / n;

% 5. MATLAB 함수로 공분산 행렬 계산
% cov 함수는 기본적으로 n-1로 나누므로 n으로 나누도록 수정
C_matlab = cov(data, 1);

% 결과 출력
fprintf('각 열의 평균:\n');
disp(mean_data);

fprintf('평균을 뺀 데이터 X:\n');
disp(X);

fprintf('공분산 행렬 C:\n');
disp(C);

fprintf('분산(x1) = %.4f\n', C(1,1));
fprintf('분산(x2) = %.4f\n', C(2,2));
fprintf('공분산(x1, x2) = %.4f\n', C(1,2));

fprintf('MATLAB 결과와 일치: %d\n', ...
    isequal(round(C,10), round(C_matlab,10)));

%% 실습 2. 표본 공분산 행렬 계산

clc;
clear;
format short;

%% 1. 원본 데이터: 각 열은 x1, x2

data = [1 2;
    2 6;
    3 9;
    5 12];

%% 2. 데이터 개수와 각 열의 평균

n = size(data, 1);

mean_val = mean(data, 1);

%% 3. 각 열에서 평균 빼기

X = data - mean_val;

%% 4. 표본 공분산 행렬 직접 계산

C = (X' * X) / (n - 1);

%% 5. MATLAB 함수로 공분산 계산

% cov(data, 0)은 표본 공분산 계산
C_matlab = cov(data, 0);

%% 6. 결과 출력

fprintf('각 열의 평균: \n');
fprintf('%.4f  %.4f\n\n', mean_val);

fprintf('표본 공분산 행렬:\n');
disp(C);

fprintf('공분산(x1) = %.4f\n', C(1,1));
fprintf('공분산(x2) = %.4f\n', C(2,2));
fprintf('공분산(x1, x2) = %.4f\n\n', C(1,2));

fprintf('MATLAB 함수 결과와 일치: %d\n', ...
    max(abs(C(:) - C_matlab(:))) < 1e-10);

%% ============================================================
%  PCA 및 Random Forest 분류 실습
%  1. 평균, 분산, 공분산 계산
%  2. Fisher Iris 데이터 불러오기
%  3. 데이터 정규화
%  4. 기존 4개 특징으로 Random Forest 학습
%  5. PCA 적용 및 회전행렬 도출
%  6. PC 특징 개수 선택
%  7. PCA 기반 Random Forest 학습
%  8. 두 모델의 성능 비교
%% ============================================================

clear;
close all;
clc;

format short;

%% ------------------------------------------------------------
%  PART 1. X1, X2 평균 / 분산 / 공분산 계산
%% ------------------------------------------------------------

disp('========================================');
disp('PART 1. 평균, 분산, 공분산 계산');
disp('========================================');

% 엑셀 자료의 X1, X2 데이터

X1 = [1.4; 1.4; 1.3; 1.5; 1.4; ...
      1.7; 1.4; 1.5; 1.4; 1.5];

X2 = [0.2; 0.2; 0.2; 0.2; 0.2; ...
      0.4; 0.3; 0.2; 0.2; 0.1];

% 데이터 결합
X12 = [X1 X2];

% 평균 계산
avg = mean(X12);

% 모집단 분산 계산
variance = var(X12, 1);

% 모집단 공분산 행렬
covariance = cov(X12, 1);

fprintf('X1 평균 = %.4f\n', avg(1));
fprintf('X2 평균 = %.4f\n', avg(2));

fprintf('X1 분산 = %.4f\n', variance(1));
fprintf('X2 분산 = %.4f\n', variance(2));

fprintf('X1, X2 공분산 = %.4f\n', covariance(1,2));

disp('공분산 행렬:');
disp(covariance);


%% ------------------------------------------------------------
%  PART 2. Fisher Iris 데이터 불러오기
%% ------------------------------------------------------------

disp('========================================');
disp('PART 2. Fisher Iris 데이터');
disp('========================================');

load fisheriris

% 4개 특징 데이터
% X1 = Sepal Length
% X2 = Sepal Width
% X3 = Petal Length
% X4 = Petal Width

data = meas;

% 품종을 숫자로 변환
% setosa = 1
% versicolor = 2
% virginica = 3

spcs2num = zeros(length(species), 1);

spcs2num(strcmp(species, 'setosa')) = 1;
spcs2num(strcmp(species, 'versicolor')) = 2;
spcs2num(strcmp(species, 'virginica')) = 3;

% 데이터 확인
disp('전체 데이터 크기:');
disp(size(data));

disp('특징별 데이터 평균:');
disp(mean(data));

disp('특징별 데이터 표준편차:');
disp(std(data));


%% ------------------------------------------------------------
%  PART 3. 학습 데이터와 평가 데이터 분리
%% ------------------------------------------------------------

disp('========================================');
disp('PART 3. 학습 / 평가 데이터 분리');
disp('========================================');

rng(3);

% 각 품종별 학습 데이터 개수
% 전체 150개 중 약 85%를 학습에 사용

trainCounts = [43 42 43];

tr_id = [];
ts_id = [];

for k = 1:3

    class_id = find(spcs2num == k);

    % 각 품종별 무작위 순서
    random_id = class_id(randperm(length(class_id)));

    % 학습 데이터
    tr_id = [tr_id; random_id(1:trainCounts(k))];

    % 평가 데이터
    ts_id = [ts_id; random_id(trainCounts(k)+1:end)];

end

% 데이터 추출
tr_data = data(tr_id, :);
tr_label = spcs2num(tr_id);

ts_data = data(ts_id, :);
ts_label = spcs2num(ts_id);

fprintf('학습 데이터 개수: %d\n', size(tr_data,1));
fprintf('평가 데이터 개수: %d\n', size(ts_data,1));


%% ------------------------------------------------------------
%  PART 4. 데이터 정규화
%% ------------------------------------------------------------

disp('========================================');
disp('PART 4. 데이터 정규화');
disp('========================================');

% 학습 데이터 평균과 표준편차
tr_mean = mean(tr_data);
tr_std = std(tr_data);

% 학습 데이터 정규화
ntr_data = (tr_data - tr_mean) ./ tr_std;

% 평가 데이터 정규화
% 학습 데이터의 평균과 표준편차를 그대로 사용

nts_data = (ts_data - tr_mean) ./ tr_std;

disp('정규화된 학습 데이터:');
disp(ntr_data(1:5,:));

disp('정규화된 평가 데이터:');
disp(nts_data(1:5,:));


%% ------------------------------------------------------------
%  PART 5. 기존 4개 특징을 이용한 Random Forest
%% ------------------------------------------------------------

disp('========================================');
disp('PART 5. 기존 4개 특징 Random Forest');
disp('========================================');

% Random Forest 생성
% 나무 개수 = 50

Mdl4 = TreeBagger(50, ntr_data, tr_label, ...
    'Method', 'classification');

% 평가 데이터 예측
pred4 = predict(Mdl4, nts_data);

% 문자형 결과를 숫자로 변환
est_label_f4 = str2double(pred4);

% 정확도 계산
accuracy_f4 = mean(est_label_f4 == ts_label) * 100;

fprintf('기존 4개 특징 정확도 = %.2f%%\n', accuracy_f4);

% 혼동행렬
figure;
confusionchart(ts_label, est_label_f4);
title('기존 4개 특징 Random Forest');


%% ------------------------------------------------------------
%  PART 6. PCA 적용 및 회전행렬 도출
%% ------------------------------------------------------------

disp('========================================');
disp('PART 6. PCA 적용');
disp('========================================');

% 학습 데이터에 PCA 적용
[coeff, tr_score, latent, tsquared, explained, mu] = ...
    pca(ntr_data);

% PCA 회전행렬 출력
disp('PCA 회전행렬 (coeff):');
disp(coeff);

% 고유값 출력
disp('고유값 (latent):');
disp(latent);

% 주성분별 설명 분산 비율
disp('설명 분산 비율 (%):');
disp(explained);

% 누적 설명 분산 비율
cum_explained = cumsum(explained);

disp('누적 설명 분산 비율 (%):');
disp(cum_explained);


%% ------------------------------------------------------------
%  PART 7. 원하는 개수의 PCA 특징 선택
%% ------------------------------------------------------------

disp('========================================');
disp('PART 7. PCA 특징 선택');
disp('========================================');

% 사용할 주성분 개수
% 1, 2, 3, 4 중 선택 가능

nPC = 2;

if nPC < 1 || nPC > 4 || nPC ~= floor(nPC)
    error('nPC는 1~4 사이의 정수여야 합니다.');
end

% 학습 데이터 PCA 변환
pca_train = tr_score(:, 1:nPC);

% 평가 데이터 PCA 변환
% 학습 데이터에서 구한 평균과 회전행렬 적용

ts_score = (nts_data - mu) * coeff;

pca_test = ts_score(:, 1:nPC);

fprintf('선택한 주성분 개수: %d\n', nPC);

fprintf('누적 설명 분산 비율: %.2f%%\n', ...
    cum_explained(nPC));


%% ------------------------------------------------------------
%  PART 8. PCA 기반 Random Forest 모델 학습
%% ------------------------------------------------------------

disp('========================================');
disp('PART 8. PCA Random Forest');
disp('========================================');

% PCA 특징을 이용한 Random Forest
MdlPCA = TreeBagger(50, pca_train, tr_label, ...
    'Method', 'classification');

% 평가 데이터 예측
pred_pca = predict(MdlPCA, pca_test);

est_label_pca = str2double(pred_pca);

% 정확도 계산
accuracy_pca = mean(est_label_pca == ts_label) * 100;

fprintf('PCA Random Forest 정확도 = %.2f%%\n', ...
    accuracy_pca);


%% ------------------------------------------------------------
%  PART 9. PCA 적용 전후 성능 비교
%% ------------------------------------------------------------

disp('========================================');
disp('PART 9. 성능 비교');
disp('========================================');

fprintf('\n');
fprintf('기존 4개 특징 정확도 : %.2f%%\n', accuracy_f4);
fprintf('PCA %d개 특징 정확도 : %.2f%%\n', ...
    nPC, accuracy_pca);

fprintf('정확도 차이 : %.2f%%p\n', ...
    accuracy_pca - accuracy_f4);

% 기존 모델 혼동행렬
figure;
confusionchart(ts_label, est_label_f4);
title('기존 모델: 4개 특징');

% PCA 모델 혼동행렬
figure;
confusionchart(ts_label, est_label_pca);
title(['PCA 모델: PC1 ~ PC', num2str(nPC)]);


%% ------------------------------------------------------------
%  PART 10. 기존 특징과 PCA 특징 시각화
%% ------------------------------------------------------------

disp('========================================');
disp('PART 10. PCA 시각화');
disp('========================================');

% 학습 데이터 품종별 인덱스
idx1 = find(tr_label == 1);
idx2 = find(tr_label == 2);
idx3 = find(tr_label == 3);

figure;

% 기존 특징 1, 2
subplot(2,2,1);

plot(ntr_data(idx1,1), ntr_data(idx1,2), 'ro');
hold on;

plot(ntr_data(idx2,1), ntr_data(idx2,2), 'go');

plot(ntr_data(idx3,1), ntr_data(idx3,2), 'bo');

title('기존 특징 X1 vs X2');
xlabel('X1');
ylabel('X2');
grid on;
hold off;


% 기존 특징 3, 4
subplot(2,2,2);

plot(ntr_data(idx1,3), ntr_data(idx1,4), 'ro');
hold on;

plot(ntr_data(idx2,3), ntr_data(idx2,4), 'go');

plot(ntr_data(idx3,3), ntr_data(idx3,4), 'bo');

title('기존 특징 X3 vs X4');
xlabel('X3');
ylabel('X4');
grid on;
hold off;


% PCA 특징 PC1, PC2
subplot(2,2,3);

plot(tr_score(idx1,1), tr_score(idx1,2), 'ro');
hold on;

plot(tr_score(idx2,1), tr_score(idx2,2), 'go');

plot(tr_score(idx3,1), tr_score(idx3,2), 'bo');

title('PCA 특징 PC1 vs PC2');
xlabel('PC1');
ylabel('PC2');
grid on;
hold off;


% PCA 특징 PC3, PC4
subplot(2,2,4);

plot(tr_score(idx1,3), tr_score(idx1,4), 'ro');
hold on;

plot(tr_score(idx2,3), tr_score(idx2,4), 'go');

plot(tr_score(idx3,3), tr_score(idx3,4), 'bo');

title('PCA 특징 PC3 vs PC4');
xlabel('PC3');
ylabel('PC4');
grid on;
hold off;


%% ------------------------------------------------------------
%  PART 11. 주성분 설명 분산 시각화
%% ------------------------------------------------------------

figure;

bar(explained);

xlabel('주성분');
ylabel('설명 분산 비율 (%)');

title('PCA 주성분별 설명 분산');

xticks(1:4);
xticklabels({'PC1','PC2','PC3','PC4'});

grid on;


%% ------------------------------------------------------------
%  PART 12. 기존 모델과 PCA 모델 정확도 비교 그래프
%% ------------------------------------------------------------

figure;

bar([accuracy_f4, accuracy_pca]);

set(gca, 'XTickLabel', ...
    {'기존 4개 특징', ['PCA ', num2str(nPC), '개 특징']});

ylabel('정확도 (%)');

title('Random Forest 성능 비교');

ylim([0 100]);

grid on;


%% ------------------------------------------------------------
%  PART 13. 최종 결과 출력
%% ------------------------------------------------------------

disp('========================================');
disp('최종 분석 결과');
disp('========================================');

fprintf('전체 데이터: %d개\n', size(data,1));

fprintf('학습 데이터: %d개\n', size(tr_data,1));

fprintf('평가 데이터: %d개\n', size(ts_data,1));

fprintf('기존 특징 개수: 4개\n');

fprintf('PCA 사용 특징 개수: %d개\n', nPC);

fprintf('기존 Random Forest 정확도: %.2f%%\n', ...
    accuracy_f4);

fprintf('PCA Random Forest 정확도: %.2f%%\n', ...
    accuracy_pca);

fprintf('\n실습 완료!\n');