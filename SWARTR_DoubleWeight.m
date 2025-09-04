function [pred_label, result]=S2MVTC_DoubleWeight(paras)


    X=paras.X;
    Y=paras.Y;
    beta=paras.beta;  %% 对应公式的β
    lambda=paras.lambda; %% 对应公式的γ
    L=paras.L;
    cls_num=paras.M;
    n_cluster=paras.N;
    result = [];
    result1 = [];
    result2 = [];
    result3 = [];


    dataName = 'BDGP';

    % 需要手动调节的参数
    mu = 1;  %% 对应公式的μ
    gama = 0;  %% 对应公式的ρ
    mu_max = 10000;

    MaxIter=7;
    innerMax=10;

    BL=64;
    alpha=1;
    viewNum=size(X,2);
    N=size(X{1},2);
    sX=[BL,N,viewNum];
    rand('seed',100);
    sumB=0;
    for it=1:viewNum
        sel_sample=X{it}(:,randsample(N,50),:);
        [pcaW,~]=eigs(cov(sel_sample'),BL);
        B{it}=pcaW'*X{it};
        Y_tensor{it}=B{it};
        sumB=sumB+B{it};
    end

    B_hat=sumB/viewNum;

    U=cell(1,viewNum);

    rand('seed',500);
    C=B_hat(:,randsample(N,n_cluster));
    [~,indx]=max(B_hat'*C,[],2);
    G=sparse(indx,1:N,1,n_cluster,N,N);


    XXT=cell(1,viewNum);
    for view=1:viewNum
        XXT{view}=X{view}*X{view}';
    end
 
    %% 初始化权重系数weightlambda,对应公式的λ
    weightlambda = 1/viewNum*ones(viewNum,1);
    for v = 1:viewNum
        %% 初始化权重矩阵W，对应公式的W
        W{v} = ones(size(B{v}));
        %% 初始化矩阵UBPX，对应公式的U
        UBPX{v} = zeros(size(B{v}));
        %% 初始化矩阵muC，对应公式的C
        muC{v} = zeros(size(B{v}));
    end

    fprintf('\n Iteration: \t');
    for iter=1:MaxIter
        fprintf('%d-th\t',iter);
        
        %% 更新投影矩阵U 对应公式的P
        for v=1:viewNum
            sum_B{v}=zeros(size(B{v}));

            % 计算矩阵YBUC，对应公式的Y
            YBUC{v} = B{v} - UBPX{v} + muC{v};
            
            % 更新拉普拉斯矩阵
            for i =1:viewNum
                % Xv的拉普拉斯矩阵
                A{i} = constructW_PKN(X{i}', 3);
                Db = diag(sum(A{i},1)+eps);
                Lb{i} = eye(size(X{1},1))-Db^-0.5*A{i}*Db^-0.5;
            end
            % 对应投影矩阵最终更新公式
            U{v}=mu*YBUC{v}*X{v}'/(mu*XXT{v}+lambda*eye(size(X{v},1))+ gama*Lb{v});


            
            % 对应公式中的Q
            UX{v}=U{v}*X{v}+UBPX{v}-muC{v}/mu;
            for u=1:viewNum
                if u==v
                    sum_B{v}=sum_B{v};
                else
                    sum_B{v}=sum_B{v}+1/viewNum*B{u};
                end
            end
        end

        %% 更新嵌入矩阵B，对应公式的B
        temp_sum=0;
        for v=1:viewNum
            % 对应嵌入矩阵的更新公式
            B{v}=normalize((beta*(B_hat)+mu*UX{v}+alpha*Y_tensor{v})/(beta+mu+alpha));
            temp_sum=temp_sum+1/viewNum*B{v};
        end

        %% 更新W
        UBPX_m = size(B{1},1);
        UBPX_n = size(B{1},2);
        for v=1:viewNum
            sum_K = zeros(UBPX_m,1); 
            % 对应公式的K
            K = weightlambda(v,1)*UBPX{v}.*UBPX{v};
            % 前k列求和
            for i=1:UBPX_m
                sum_K=sum_K+K(:,i);
            end
            for j=1:UBPX_n
                theta = 1/UBPX_m+1/(UBPX_n*mu)*sum_K;
                W{v}(:,j) = max(theta-1/mu*K(:,j),0);
            end
        end

        %% 更新公式中的U
        for v=1:viewNum
            H = B{v}-U{v}*X{v}+1/mu*muC{v};
            for i=UBPX_m
                for j=UBPX_n
                    UBPX{v}(i,j)=(mu*H(i,j))/(mu+2*weightlambda(v,1)*W{v}(i,j));
                end
            end
        end


        %% 更新公式中的λ
        for v=1:viewNum
            weightlambda(v,1) = norm(sqrt(W{v}.*(B{v}-U{v}*X{v})),'fro');
        end
        
        %% 跟新公式中的C
        for v=1:viewNum
            muC{v} = muC{v}+mu*(B{v}-U{v}*X{v}-UBPX{v});
        end
        mu = min(mu_max,1.1*mu);

        %%
        B_tensor=cat(3,B{:,:});
        SumP=zeros(sX);
        for i=3:3
            b=shiftdim(B_tensor,i-1);
            p=shiftdim(prox_tnn(b,0,[],L),4-i);

        end
        tensor_Y=p;
        for v=1:viewNum
            Y_tensor{v}=tensor_Y(:,:,v);
        end

        B_hat=normalize(temp_sum);
        alpha=alpha*1.1;

        %% 目标函数值 
        part1=0;part2=0;part3=0;
        for v=1:viewNum
            part1=part1+weightlambda(v,1)*norm(sqrt(W{v}.*(B{v}-U{v}*X{v})),'fro')+...
                    mu/2*(norm(W{v},'fro')^2) + lambda/2*(norm(U{v},'fro')^2);
        end
      
        for v=1:viewNum
            part2=part2+beta/2*(norm(B{v}-B_hat,'fro')^2)+1/2*(norm(B{v}-Y_tensor{v},'fro')^2);
        end

        
        % for v=1:viewNum
        %     part3=part3+trace(U{i}*Lb{i}*U{i}');
        % end

        result = [result,part1+part2+part3];
        % result2 = [result2,part2];
        % result3 = [result3,part3];

        % %% 绘制每个视图下的tsne图
        % for i = 1:viewNum
        %     reduced_data1 = tsne(B{i}');
        %     res = predlabel(B{i},G,innerMax,N,n_cluster,Y);
        %     figure;
        %     gscatter(reduced_data1(:, 1), reduced_data1(:, 2), Y');
        %     hobj=gca;
        %     % 去除刻度和数字
        %     set(gca,'xtick',[],'xticklabel',[]);
        %     set(gca,'ytick',[],'yticklabel',[]);
        %     legend('off');
        %     res_acc(i,iter) = res(1);
        %     savefig(gcf,sprintf('./DoubleWeighted_imgs/%s/fig/iter_%d_view_%d.fig',dataName,iter,i));
        %     exportgraphics(gcf,sprintf('./DoubleWeighted_imgs/%s/eps/iter_%d_view_%d.eps',dataName,iter,i));
        % end
        % 
        % hold off;
        % 
        % 
        % %% 绘制全局tsne图
        % figure;
        % for i=1:viewNum
        %     reduced_data = tsne(B{i}');
        %     gscatter(reduced_data(:, 1), reduced_data(:, 2), Y');
        %     hold on;
        % end
        % res = predlabel(B_hat,G,innerMax,N,n_cluster,Y);
        % hobj=gca;
        % % 去除刻度和数字
        % set(gca,'xtick',[],'xticklabel',[]);
        % set(gca,'ytick',[],'yticklabel',[]);
        % % 去除四周边框
        % % set(hobj.XAxis,'Visible','off');
        % % set(hobj.YAxis,'Visible','off');
        % legend('off');
        % res_acc(i+1,iter) = res(1);
        % savefig(gcf,sprintf('./DoubleWeighted_imgs/%s/fig/iter_%d_global.fig',dataName,iter));
        % exportgraphics(gcf,sprintf('./DoubleWeighted_imgs/%s/eps/iter_%d_global.eps',dataName,iter));
        % hold off;
        
        % res = predlabel(B_hat,G,innerMax,N,n_cluster,Y);
        % disp(res(1));
    end
    
    % save(sprintf('./DoubleWeighted_imgs/%s/acc.mat',dataName),"res_acc");
    
    % result = [result1;result2;fliplr(result3)];
    % normalized_result = zeros(size(result));
    % % 按行进行归一化
    % for i = 1:size(result, 1)
    %     % 计算第 i 行的最小值和最大值
    %     min_val = min(result(i, :));
    %     max_val = max(result(i, :));
    % 
    %     % 对第 i 行进行归一化
    %     normalized_result(i, :) = (result(i, :) - min_val) / (max_val - min_val);
    % end
    % 
    % result = normalized_result.';
    result = fliplr(result);
    result = result.';
    % save(sprintf('./handwritten_result.mat'),"result");
    
    for iterInner=1:innerMax
        C=fillmissing(normalize(B_hat*G'),'constant',1);
        rho=.001;mu=.01;
        for iterIn=1:3
            grad=-B_hat*G';
            C=fillmissing(normalize(C-1/mu*grad),'constant',1);
        end


        [~,indx]=max(B_hat'*C,[],2);
        G=sparse(indx,1:N,1,n_cluster,N,N);
    end
    [~,pred_label]=max(G,[],1);

end





function[X,tnn]=prox_tnn(Y,rho,transform,rank_low)

    [n1,n2,n3]=size(Y);
    r3=min(rank_low,n3);
    if nargin==3
        if transform.l<0
            error("property L'*L=L*L'=l*I does not holds for some l>0.");
        end
    else

        transform.L=@fft;transform.l=n3;transform.inverseL=@ifft;
    end

    X=zeros(n1,n2,n3);
    tnn=0;
    if isequal(transform.L,@fft)
        Y=fft(Y,[],3);
        X(:,:,1)=Y(:,:,1);
        halfr3=r3;
        for i=2:halfr3
            X(:,:,i)=Y(:,:,i);
            X(:,:,n3+2-i)=conj(X(:,:,i));
        end
        X=ifft(X,[],3);
    else

        Y=lineartransform(Y,transform);
        for i=1:r3
            [U,S,V]=svd(Y(:,:,i),'econ');
            S=diag(S);
            r=length(find(S>rho));
            if r>=1
                S=S(1:r)-rho;
                X(:,:,i)=U(:,1:r)*diag(S)*V(:,1:r)';
                tnn=tnn+sum(S);
            end
        end
        tnn=tnn/transform.l;
        X=inverselineartransform(X,transform);
    end
end

function res = predlabel(B,G,innerMax,N,n_cluster,Y)
    for iterInner = 1:innerMax
        C = fillmissing(normalize(B * G'), 'constant', 1);
        rho = 0.001; mu = 0.01;
        for iterIn = 1:3
            grad = -B * G';
            C = fillmissing(normalize(C - 1 / mu * grad), 'constant', 1);
        end

        [~, indx] = max(B' * C, [], 2);
        G = sparse(indx, 1:N, 1, n_cluster, N, N);
    end
    [~, predlabel] = max(G, [], 1);
    res = Clustering8Measure(Y, predlabel);
end