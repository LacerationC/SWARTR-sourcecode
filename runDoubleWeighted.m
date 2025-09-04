clear all; 
close all; 
clc;
warning off;



addpath('datasets\dataset_huizong\','Utility','anchor','measure','datasets')

% 添加 Kernel KMeans 所需的函数路径
addpath('Utility/kernel_kmeans')


% ds ={'3-sources','ORL_3view','ORL','20newsgroups','BDGP','uci-digit','handwritten','NUS'};
ds = {'ORL'};
dataName = ds{1};
% 设置不同迭代次数
% BDGP：4；    
for dsi = 1:length(ds)
    dataName = ds{dsi}; 
    fprintf('\n Dataset: %s \n', dataName);
    data = dataName;

    switch data
        case {'ORL','NUS','handwritten','uci-digit','BDGP','3-sources','scene','CiteSeer', 'Cora','100Leaves', '20newsgroups','BBC','CCV','BBCSport','ORL_3view','COIL20','NUSWIDEOBJ','AwA_fea'}
            load([data, '.mat']);
            V = size(X, 2); % 获取视角数量
            N = length(Y); % 样本数量
            anchorFilename = [data, '_anchor.mat'];

            if ~exist(anchorFilename, 'file')
                % 使用核KMeans生成锚点
                fprintf('Generating anchor points using Kernel KMeans...\n');
                Anchor = generateAnchors(X, V, data);
                save(anchorFilename, 'Anchor');
            end
            load(anchorFilename); % 载入已保存的锚点集
            [Beta, Lambda, L] = getParametersForDataset(data);
    
    end

    resultsAll = [];
    V = size(X, 2);
    N = length(Y);
    
    %% 非线性锚点嵌入
    fprintf('The Nonlinear Anchor Embedding:');
    for it = 1:V
        fprintf('%d \t', it);
%          K = computeKernelMatrix(X{it}, Anchor{it}, 'ChiSquare', []);
%     feaVec = K'; % 转置以匹配维度
%     % 中心化
%     X{it} = bsxfun(@minus, feaVec, mean(feaVec, 2));%卡方核
%           dist = pdist2(X{it}, Anchor{it}, 'cityblock'); % L1距离
%           sigma = mean(min(dist, [], 2)) * 2; % 调整sigma为L1距离的均值
%           feaVec = exp(-dist / sigma); % 拉普拉斯核公式
        dist = EuDist2(X{it}, Anchor{it}, 0); 
        sigma = mean(min(dist, [], 2).^0.5) * 2;
        feaVec = exp(-dist / (2 * sigma * sigma));%RBF核
       X{it} = bsxfun(@minus, feaVec', mean(feaVec', 2)); % 将原始特征映射到一种新的特征空间，使得不同视角的数据在新的特征空间中具有更好的表示效果
    end
    clear feaVec dist sigma Anchor it

    cls_num = length(unique(Y));
    total_iterations = length(L) * length(Beta) * length(Lambda);
    current_iteration = 0;

    for rl = 1:length(L)
        for ib = 1:length(Beta)
            for il = 1:length(Lambda)
                %% 参数设置
                cls_num = length(unique(Y));
                n_cluster = numel(unique(Y));
                V = length(X); 
                N = size(X{1}, 2); 
                paras.X = X;
                paras.beta = Beta(ib);
                paras.lambda = Lambda(il);
                paras.L = L(rl);
                paras.M = cls_num;
                paras.N = n_cluster;
                paras.Y = Y;
                
                % ----------------------------------CLUSTERING------------------------------------------------
                tic;
                pred_label_SWARTR = SWARTR_function(paras);
                %[pred_label_SWARTR_SPL]= SWARTR_functionWithSPL(paras);
                % 添加ASR
                %[pred_label_SWARTR_SPL_ASR] = SWARTR_functionWithSPL_ASR(paras);
                % 双权重矩阵
                [pred_label_SWARTR_DoubleWeight, min_result] = SWARTR_DoubleWeight(paras);
                execution_times = toc;
                % ----------------------------------RESULTS---------------------------------------------------
                
                res_cluster_SWARTR = Clustering8Measure(Y, pred_label_SWARTR);
                %res_cluster_SWARTR_SPL = Clustering8Measure(Y, pred_label_SWARTR_SPL);
                % 加入ASR后的评估
%                res_cluster_SWARTR_SPL_ASR = Clustering8Measure(Y, pred_label_SWARTR_SPL_ASR);
                % 双权重矩阵
                res_cluster_SWARTR_DoubleWeight = Clustering8Measure(Y, pred_label_SWARTR_DoubleWeight);

                current_iteration = current_iteration + 1;
                remainingTime = execution_times * (total_iterations - current_iteration);
                hours = floor(remainingTime / 3600);
                minutes = floor(mod(remainingTime, 3600) / 60);
                seconds = floor(mod(remainingTime, 60));
                fprintf('Iteration: %d/%d\n', current_iteration, total_iterations);
                fprintf('Estimated time remaining: %02d:%02d:%02d\n', hours, minutes, seconds);
                fprintf(['\n Beta: %.5f, Lambda: %.5f , L: %0.0f ----->\n'], Beta(ib), Lambda(il), L(rl));
                
                % 打印结果对比
                fprintf(['SWARTR: \tACC:%.4f\t NMI:%.4f\t Purity:%.4f\t F-score:%.4f\t PRE:%.4f\t REC:%.4f\t AR:%.4f\t Entropy:%.4f\n'], res_cluster_SWARTR);
                %fprintf(['SWARTR_SPL: \tACC:%.4f\t NMI:%.4f\t Purity:%.4f\t F-score:%.4f\t PRE:%.4f\t REC:%.4f\t AR:%.4f\t Entropy:%.4f\n'], res_cluster_SWARTR_SPL);
                % 加入ASR后
%                fprintf(['SWARTR_SPL_ASR: \tACC:%.4f\t NMI:%.4f\t Purity:%.4f\t F-score:%.4f\t PRE:%.4f\t REC:%.4f\t AR:%.4f\t Entropy:%.4f\n'], res_cluster_SWARTR_SPL_ASR);
                % 加入ASR后
                fprintf(['SWARTR_SPL_DoubleWeight: \tACC:%.4f\t NMI:%.4f\t Purity:%.4f\t F-score:%.4f\t PRE:%.4f\t REC:%.4f\t AR:%.4f\t Entropy:%.4f\n'], res_cluster_SWARTR_DoubleWeight);

                result_SWARTR = [Beta(ib), Lambda(il), L(rl), res_cluster_SWARTR, execution_times];
                %result_SWARTR_SPL = [Beta(ib), Lambda(il), L(rl), res_cluster_SWARTR_SPL, execution_times];
                
                % 保存所有结果
                resultsAll = [resultsAll; result_SWARTR];
            end
        end
    end

    currentDateTime = datestr(now, 'yyyy-mm-dd_HH-MM-SS'); 
    filename = strcat('D:\MATLAB\SWARTR-main\SWARTR-main\UnfilteredResults\', dataName, '_', currentDateTime, '_results.mat');
    
    if ~exist('UnfilteredResults', 'dir')
        mkdir('UnfilteredResults');
    end
    
    % save(filename, 'resultsAll');
    
    clear X Y Anchor Alpha Beta Gamma Lambda resultsAll L res_cluster execution_times Manchor
end


%% 函数部分

% 用于生成锚点的函数
function Anchor = generateAnchors(X, V, dataName)
    Anchor = cell(1, V);
    for it = 1:V
        switch dataName
            case '3-sources'
                num_anchors = 75;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case '100Leaves'
                num_anchors = 100;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case '20newsgroups'
                num_anchors = 170;
                kernel_type = 'Gaussian';
                kernel_param = 1;
             case 'BBC'
                num_anchors = 150;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'CCV'
                num_anchors = 200;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'BBCSport'
                num_anchors = 180;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'ORL'
                num_anchors = 190;
                kernel_type = 'Polynomial';
                kernel_param = 1;
            case 'ORL_3view'
                num_anchors = 165;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'COIL20'
                num_anchors = 100;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'NUSWIDEOBJ'
                num_anchors = 6000;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'scene'
                num_anchors = 800;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'Cora'
                num_anchors = 500;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'CiteSeer'
                num_anchors = 900;
                kernel_type = 'Gaussian';
                kernel_param = 1;
             case 'BDGP'
                num_anchors = 300;
                kernel_type = 'Gaussian';
                kernel_param = 1;
             case 'uci-digit'
                num_anchors = 600;
                kernel_type = 'Gaussian';
                kernel_param = 1;
            case 'handwritten'
                num_anchors = 520;
                kernel_type = 'Gaussian';
                kernel_param = 1;
              case 'NUS'
                num_anchors = 900;
                kernel_type = 'Gaussian';
                kernel_param = 1;
                
                
        end
        
        if strcmp(kernel_type, 'Gaussian') || strcmp(kernel_type, 'Polynomial')
            % 计算核矩阵
            K = computeKernelMatrix(X{it}, X{it}, kernel_type, kernel_param);
            % 核KMeans聚类
        if strcmp(kernel_type, 'ChiSquare')
            K = computeKernelMatrix(X{it}, X{it}, 'ChiSquare', []);
            [~, anchor_idx] = kernelKMeans(K, num_anchors);
            Anchor{it} = X{it}(anchor_idx, :);
        end
[~, anchor_idx] = kernelKMeans(K, num_anchors);

% 检查是否有 0 的索引
zero_indices = find(anchor_idx == 0);

if ~isempty(zero_indices)
    % 生成有效索引的集合，不包括 0
    valid_indices = 1:size(X{it}, 1);

    % 替换 anchor_idx 中的 0 索引为有效的随机索引
    for i = 1:length(zero_indices)
        anchor_idx(zero_indices(i)) = valid_indices(randi(length(valid_indices)));
    end
end

% 生成锚点
Anchor{it} = X{it}(anchor_idx, :);

        else
            % 默认使用随机采样生成锚点
            Anchor{it} = X{it}(randsample(size(X{it}, 1), num_anchors), :);
        end
    end
end

% 用于根据数据集名称获取参数的函数
function [Beta, Lambda, L] = getParametersForDataset(dataName)
    switch dataName
        case '3-sources'
            Beta = 0.1;
            Lambda = 0.00001;
            L = 18;
        case '100Leaves'
            Beta = 0.1;
            Lambda = 0.01;
            L = 18;
        case '20newsgroups'
            Beta = 1;
            Lambda = 0.0001;
            L = 10;
        case 'CCV'
            Beta = 0.1; 
            Lambda = 0.00001;
            L = 18;
        otherwise
            Beta = 1; % 默认Beta值
            Lambda = 0.001; % 默认Lambda值
            L = 16; % 默认L值
    end
end

% 核函数计算
function K = computeKernelMatrix(X1, X2, kernel_type, kernel_param)
    switch kernel_type
        case 'Gaussian'
            dist = EuDist2(X1, X2, 0); 
            sigma = kernel_param; 
            K = exp(-dist / (2 * sigma * sigma));
        case 'Polynomial'
            K = (X1 * X2').^kernel_param;
        case 'ChiSquare' % 新增卡方核
            K = zeros(size(X1, 1), size(X2, 1));
            for i = 1:size(X1, 1)
                for j = 1:size(X2, 1)
                    K(i,j) = sum(2 * X1(i,:) .* X2(j,:) ./ (X1(i,:) + X2(j,:) + eps)); % 加eps防止除零
                end
            end
        otherwise
            error('Unsupported kernel type');
    end
end

% 核KMeans聚类
function [label, anchor_idx] = kernelKMeans(K, num_clusters, max_iter)
    % kernelKMeans - 执行核k-means聚类.
    %
    % 语法:  [label, anchor_idx] = kernelKMeans(K, num_clusters, max_iter)
    %
    % 输入:
    %   K - 核矩阵 (N x N)
    %   num_clusters - 聚类数量 (标量)
    %   max_iter - 最大迭代次数 (可选，默认 = 100)
    %
    % 输出:
    %   label - 每个数据点的聚类标签 (N x 1)
    %   anchor_idx - 锚点的索引 (num_clusters x 1)
    
    if nargin < 3
        max_iter = 100; % 默认最大迭代次数
    end
    
    % 初始化
    N = size(K, 1);
    label = randsample(num_clusters, N, true); % 随机初始化标签
    prev_label = zeros(N, 1);
    iter = 0;
    
    % 迭代进行更新，直到标签不再变化或者达到最大迭代次数
    while ~isequal(label, prev_label) && iter < max_iter
        iter = iter + 1;
        prev_label = label;
        dist = zeros(N, num_clusters);
        
        % 计算每个点到各聚类中心的距离
        for j = 1:num_clusters
            cluster = (label == j);
            K_cluster = K(cluster, cluster);
            if sum(cluster) == 0
                dist(:, j) = inf;
            else
                cluster_size = sum(cluster);
                dist(:, j) = diag(K) - 2 * sum(K(:, cluster), 2) / cluster_size + sum(sum(K_cluster)) / cluster_size^2;
            end
        end
        
        % 更新标签
        [~, label] = min(dist, [], 2);
    end
    
    % 获取每个聚类的锚点索引
    anchor_idx = zeros(num_clusters, 1);
    for j = 1:num_clusters
        cluster = find(label == j);
        if ~isempty(cluster)
            anchor_idx(j) = cluster(1); % 选取每个簇的第一个点作为锚点
        end
    end
end
