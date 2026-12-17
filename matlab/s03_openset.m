function s03_openset()
root=fileparts(fileparts(mfilename('fullpath'))); load(fullfile(root,'data','imu_runs.mat'),'runs');
[cfg,o,d,terr]=final_cfg(); D=build_features(runs,cfg); X=feat_transform(D.X,'log'); alpha=.05; nrep=5; tic
for r=1:nrep, B{r}=ae_bank(X,D,terr,o,r); end %#ok<AGROW>
fprintf('banks %.0fs\n',toc); save(fullfile(root,'results','banks.mat'),'B','-v7.3');
det=["Proposed","OCSVM","iForest","LOF","kNN","Mahalanobis","PCA","AE-pooled","AE-pooled+MD","SVM-MSP","MLP-MSP"]; nr=[5 1 3 1 1 1 1 3 3 1 3];
ok=ismember(D.terrain,terr)&D.run<=5; P=cell(1,4);
parfor un=1:4
    kc=setdiff(1:4,un); kn=terr(kc); rows={}; W={};
    for f=1:5
        te=ok&D.run==f; tr=ok&ismember(D.terrain,kn)&D.run~=f; yt=D.terrain(te);
        yp=svm_fitpred(X(tr,:),D.terrain(tr),X(te,:),f); %#ok<PFBNS>
        for k=1:numel(det), for r=1:nr(k) %#ok<PFBNS>
            pr=yp; nm=char(det(k));
            switch nm
                case 'Proposed', u=detect_run(B{r},f,kc,d,alpha); %#ok<PFBNS>
                otherwise, u=base_run(nm,X,D,kn,terr,f,d.M,alpha,1000*r+10*f);
            end
            rows{end+1}=[table(terr(un),det(k),r,f,'VariableNames',{'unknown','detector','rep','fold'}) struct2table(osr_metrics(u,yt,pr,kn))]; %#ok<PFBNS>
            if r==1, n=numel(u); W{end+1}=table(repmat(terr(un),n,1),repmat(det(k),n,1),f*ones(n,1),yt,pr,u,'VariableNames',{'unknown','detector','run','y','svm','u'}); end
        end, end
    end
    P{un}={vertcat(rows{:}),vertcat(W{:})};
end
T=[];W=[]; for i=1:4, T=[T;P{i}{1}]; W=[W;P{i}{2}]; end %#ok<AGROW>
writetable(T,fullfile(root,'results','03_openset.csv')); writetable(W,fullfile(root,'results','03_openset_windows.csv'));
v={'AUROC','AUPR','FPR95','TPR','FPR','BalAcc','ClosedAcc','CCR','OpenF1','OSCR'};
for k=["grass","ALL"], q=T; if k~="ALL", q=T(T.unknown==k,:); end
  G=groupsummary(q,'detector','mean',v); G.Properties.VariableNames=strrep(G.Properties.VariableNames,'mean_',''); fprintf('== unknown: %s\n',k); disp(sortrows(G,'AUROC','descend')); end
G=groupsummary(T(T.detector=="Proposed",:),'unknown','mean',v); disp(G); fprintf('total %.0fs\n',toc);
end
