function check_trainer()
% Our trainer vs trainnet on one 70/15/15 split (rng 42)
root=fileparts(fileparts(mfilename('fullpath'))); load(fullfile(root,'data','imu_runs.mat'),'runs');
[cfg,o]=default_cfg(); D=build_features(runs,cfg); kn=["asp","bipo","humji"]; rng(42);
for c=1:3, X=D.X(D.run<=5&D.terrain==kn(c),:); n=size(X,1); p=randperm(n); a=round(.7*n); r=X(p(a+1:end),:); tr{c}=X(p(1:a),:); q=randperm(size(r,1)); te{c}=r(q(round(size(r,1)*.5)+1:end),:); end
Xg=D.X(D.terrain=="grass",:);
opt=trainingOptions('adam','MaxEpochs',150,'MiniBatchSize',32,'InitialLearnRate',1e-3,'Shuffle','every-epoch','Verbose',false,'Plots','none');
for c=2:3
  mn=min(tr{c});rg=max(tr{c})-mn;s=@(x)(x-mn)./rg; A=[];B=[];
  for k=1:8
    n=ae_train(s(tr{c}),o,k); A(k,:)=[mean(ae_scores(n,s(tr{c}))) mean(ae_scores(n,s(te{c}))) mean(ae_scores(n,s(Xg)))];
    rng(k); L=[featureInputLayer(27) fullyConnectedLayer(14) reluLayer fullyConnectedLayer(4) reluLayer fullyConnectedLayer(14) reluLayer fullyConnectedLayer(27)];
    tic; m=trainnet(s(tr{c}),s(tr{c}),L,'mse',opt); tt=toc; e=@(x)mean(mean((s(x)-predict(m,s(x))).^2,2)); B(k,:)=[e(tr{c}) e(te{c}) e(Xg)];
  end
  fprintf('%s ours train/test/field %s +- %s | trainnet %s +- %s (%.1fs per net)\n',kn(c),mat2str(mean(A),3),mat2str(std(A),2),mat2str(mean(B),3),mat2str(std(B),2),tt);
end
end
