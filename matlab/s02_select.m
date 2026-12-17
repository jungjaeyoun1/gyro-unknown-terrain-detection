function s02_select()
% Model selection with known terrains only (pseudo-unknown AUROC); test AUROC printed for reference.
root=fileparts(fileparts(mfilename('fullpath'))); load(fullfile(root,'data','imu_runs.mat'),'runs');
[cfg,o0]=default_cfg(); D=build_features(runs,cfg); terr=["asp","bipo","humji","grass"]; rows={};
A={'raw','minmax',0,false;'log','zscore',0,false;'log','zscore',0,true;'log','zscore',.3,true;'log','zscore',.6,true;'log','minmax',0,false};
for a=1:6
  X=feat_transform(D.X,A{a,1}); o=o0; o.scale=A{a,2}; o.noise=A{a,3}; o.linlat=A{a,4};
  for rep=1:2
    B=ae_bank(X,D,terr,o,rep);
    for w=["none","diag","full20","full50","full80"], for nrm=["train","run"], for fu=["recon","mahal","max","sum"], for M=[1 8], for loo=[false true]
        if loo&&nrm=="train", continue, end, if M==1&&startsWith(w,"full")&&w~="full20", continue, end
        d=struct('white',regexprep(char(w),'\d',''),'shr',max([0 str2double(extractAfter(w,"full"))/100]),'norm',char(nrm),'fuse',char(fu),'K',5,'M',M,'loo',loo); 
        for un=1:4, kc=setdiff(1:4,un); u=[];y=[];pa=[];
            for f=1:5, [v,p]=detect_run(B,f,kc,d,.05); u=[u;v]; y=[y;B.y{f}]; pa=[pa p]; end %#ok<AGROW>
            isu=y==terr(un); [~,~,~,au]=perfcurve(isu,u,true);
            rows(end+1,:)={a,rep,w,nrm,fu,M,loo,terr(un),100*mean(pa),100*au,100*mean(u(isu)>0),100*mean(u(~isu)>0)}; %#ok<AGROW>
        end
    end,end,end,end,end
  end
end
T=cell2table(rows,'VariableNames',{'ae','rep','white','norm','fuse','M','loo','unknown','pseudoAUC','testAUC','TPR','FPR'}); writetable(T,fullfile(root,'results','02_selection.csv'));
G=groupsummary(T,{'ae','white','norm','fuse','M','loo'},'mean',{'pseudoAUC','testAUC','TPR','FPR'}); G=sortrows(G,'mean_pseudoAUC','descend'); disp(G(1:10,:)); x=G(G.ae==2&G.M==8&G.norm=="run"&ismember(G.fuse,["recon","max","sum"]),:); disp(sortrows(x,{'loo','white','fuse'}));
fprintf('LOO only:\n'); L=G(G.loo,:); disp(L(1:12,:)); fprintf('rank corr pseudo vs test %.2f\n',corr(G.mean_pseudoAUC,G.mean_testAUC,'type','Spearman'));
for un=terr, g=groupsummary(T(T.unknown==un&T.loo,:),{'ae','white','norm','fuse','M'},'mean',{'pseudoAUC','testAUC','TPR','FPR'}); g=sortrows(g,'mean_pseudoAUC','descend'); fprintf('selected with known terrains only, unknown=%s\n',un); disp(g(1:3,:)); end
b=L(1,:); i=T.ae==b.ae&T.white==b.white&T.norm==b.norm&T.fuse==b.fuse&T.M==b.M&T.loo==b.loo; disp(groupsummary(T(i,:),'unknown','mean',{'pseudoAUC','testAUC','TPR','FPR'}));
end
