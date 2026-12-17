function s04_closedset()
% Closed-set classifiers (leave-one-run-out) on {Road,Ground,Pathway} and on all four terrains + Block
root=fileparts(fileparts(mfilename('fullpath'))); load(fullfile(root,'data','imu_runs.mat'),'runs');
cfg=final_cfg(); D=build_features(runs,cfg); Xr=D.X; Xl=feat_transform(D.X,'log');
S={["asp","bipo","humji"],["asp","bipo","humji","grass"],["asp","bodo","bipo","humji","grass"]}; sn=["3-class","4-class","5-class(+Block)"];
cl=["SVM-RBF(raw)","SVM-RBF(log)","SVM-linear","RandomForest","kNN","LDA","MLP","1D-CNN(raw gyro)"]; rows={}; W={};
for s=1:3, ok=ismember(D.terrain,S{s})&D.run<=5;
  for k=1:numel(cl), nrep=1; if ismember(k,[4 7 8]), nrep=3; end
   for r=1:nrep, for f=1:5
     a=ok&D.run~=f; t=ok&D.run==f; X=Xl; if k==1, X=Xr; end
     mu=mean(X(a,:)); sg=std(X(a,:)); Z=(X-mu)./sg; y=D.terrain(a); yt=D.terrain(t); rng(100*r+f);
     switch k
      case {1,2}, m=fitcecoc(Z(a,:),y,'Learners',templateSVM('KernelFunction','rbf','KernelScale','auto')); p=predict(m,Z(t,:));
      case 3, m=fitcecoc(Z(a,:),y,'Learners',templateSVM('KernelFunction','linear')); p=predict(m,Z(t,:));
      case 4, m=TreeBagger(200,Z(a,:),y); p=string(predict(m,Z(t,:)));
      case 5, m=fitcknn(Z(a,:),y,'NumNeighbors',5); p=predict(m,Z(t,:));
      case 6, m=fitcdiscr(Z(a,:),y,'Gamma',.1); p=predict(m,Z(t,:));
      case 7, m=fitcnet(Z(a,:),y,'LayerSizes',[32 16],'Lambda',1e-4); p=predict(m,Z(t,:));
      case 8, p=cnn(D.raw(a),y,D.raw(t),S{s});
     end
     p=string(p); ps=vote(p,yt,8); c=S{s}; 
     rows{end+1}=[table(sn(s),cl(k),r,f,'VariableNames',{'task','model','rep','fold'}) met(yt,p,c,'') met(yt,ps,c,'_vote')]; %#ok<AGROW>
     if r==1, W{end+1}=table(repmat(sn(s),numel(p),1),repmat(cl(k),numel(p),1),f*ones(numel(p),1),yt,p,ps,'VariableNames',{'task','model','run','y','pred','vote'}); end %#ok<AGROW>
   end, end
  end
end
T=vertcat(rows{:}); writetable(T,fullfile(root,'results','04_closedset.csv')); writetable(vertcat(W{:}),fullfile(root,'results','04_closedset_windows.csv'));
disp(groupsummary(T,{'task','model'},'mean',{'Acc','Prec','Rec','F1','Kappa','MCC','Acc_vote','F1_vote'}))
end
function q=met(y,p,c,sfx)
C=confusionmat(y,p,'Order',c); n=sum(C,'all'); tp=diag(C); pr=mean(tp./max(1,sum(C,1)')); rc=mean(tp./sum(C,2)); f=macroF1(y,p,c)/100;
po=sum(tp)/n; pe=sum(sum(C,1)'.*sum(C,2))/n^2; tk=sum(C,2); pk=sum(C,1)'; mcc=(sum(tp)*n-tk'*pk)/max(eps,sqrt((n^2-pk'*pk)*(n^2-tk'*tk)));
q=array2table([100*po 100*pr 100*rc 100*f (po-pe)/(1-pe) mcc],'VariableNames',strcat({'Acc','Prec','Rec','F1','Kappa','MCC'},sfx));
end
function v=vote(p,y,M)
v=p; for t=unique(y)', i=find(y==t); for k=1:numel(i), w=p(i(max(1,k-M+1):k)); [u,~,j]=unique(w); n=accumarray(j,1); b=u(n==max(n)); if ismember(p(i(k)),b), v(i(k))=p(i(k)); else, v(i(k))=b(1); end, end, end
end
function p=cnn(R,y,Rt,c)
n0=min(cellfun("size",[R;Rt],1)); cut=@(q)cellfun(@(x)x(1:n0,:),q,"uni",0); R=cut(R); Rt=cut(Rt); A=cat(3,R{:}); mu=mean(A,[1 3]); sg=std(A,0,[1 3]); nz=@(q)cellfun(@(x)(x-mu)./sg,q,'uni',0);
L=[sequenceInputLayer(3,MinLength=n0) convolution1dLayer(9,32,Padding="same") batchNormalizationLayer reluLayer maxPooling1dLayer(4,Stride=4) ...
   convolution1dLayer(7,64,Padding="same") batchNormalizationLayer reluLayer maxPooling1dLayer(4,Stride=4) convolution1dLayer(5,64,Padding="same") reluLayer globalAveragePooling1dLayer dropoutLayer(.3) fullyConnectedLayer(numel(c)) softmaxLayer];
op=trainingOptions('adam','MaxEpochs',30,'MiniBatchSize',32,'InitialLearnRate',1e-3,'L2Regularization',1e-3,'Shuffle','every-epoch','Verbose',false,'Plots','none','ExecutionEnvironment','cpu');
n=trainnet(nz(R),categorical(y,c),L,'crossentropy',op); p=string(scores2label(minibatchpredict(n,nz(Rt),'ExecutionEnvironment','cpu'),c)); p=p(:);
end
