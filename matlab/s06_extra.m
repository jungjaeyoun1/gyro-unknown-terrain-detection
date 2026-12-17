function s06_extra()
% Block (bodo) and Lawn (jandi) as additional unknowns, run time, paired tests
root=fileparts(fileparts(mfilename('fullpath'))); load(fullfile(root,'data','imu_runs.mat'),'runs');
[cfg,o,d,terr]=final_cfg(); D=build_features(runs,cfg); X=feat_transform(D.X,'log'); ok=ismember(D.terrain,terr)&D.run<=5;
sc={[1 2 3],[1 2 3 4]}; rows={};
for s=1:2, kc=sc{s}; kn=terr(kc);
  for r=1:3, for f=1:5
    B=ae_bank_f(X,D,terr,o,r,f,kc); % only what fold f needs
    tr=ok&ismember(D.terrain,kn)&D.run~=f;
    for e=["bodo","jandi"], i=D.terrain==e; if e=="bodo", i=i&D.run==f; end
        B2=B; B2.y{f}=D.terrain(i); for c=kc, [q.E,q.D]=ens_resid(B.M{c},X(i,:)); B2.out{c,f}=q; end
        u=detect_run(B2,f,kc,d,.05); p=svm_fitpred(X(tr,:),D.terrain(tr),X(i,:),f);
        rows{end+1}=table(s+2,e,r,f,100*mean(u>0),100*mean(p=="asp"),100*mean(p=="bipo"),100*mean(p=="humji"),100*mean(p=="grass"),'VariableNames',{'nKnown','terrain','rep','fold','rejected','asRoad','asGround','asPathway','asField'}); %#ok<AGROW>
    end
  end, end
end
T=vertcat(rows{:}); writetable(T,fullfile(root,'results','06_extra_unknowns.csv')); disp(groupsummary(T,{'nKnown','terrain'},'mean',{'rejected','asRoad','asGround','asPathway','asField'}))
% run time per 2-s window, single CPU thread, MATLAB
maxNumCompThreads(1); W=runs(1).gyro(2101:2300,:); c2=cfg; R1=runs(1); R1.t=(0:199)'/100; R1.gyro=W; R1.acc=W; c2.t0=0; c2.t1=1.99; c2.win=2;
tf=timeit(@()build_features(R1,c2)); x=X(1,:); kc=1:3; tr=ok&ismember(D.terrain,terr(kc)); mu=mean(X(tr,:)); sg=std(X(tr,:));
for c=kc, M{c}=ens_fit(X(tr&D.terrain==terr(c),:),o,c); end, ta=timeit(@()cellfun(@(m)sum(ens_resid(m,x),'all'),M)); %#ok<AGROW>
sv=fitcecoc((X(tr,:)-mu)./sg,D.terrain(tr),'Learners',templateSVM('KernelFunction','rbf','KernelScale','auto')); ts=timeit(@()predict(sv,(x-mu)./sg));
np=3*o.K*(27*14+14+14*4+4+4*14+14+14*27+27); fprintf('time/window ms: features %.3f, AE ensembles %.3f, SVM %.3f | AE params %d\n',1e3*[tf ta ts],np);
writetable(table(1e3*tf,1e3*ta,1e3*ts,np,'VariableNames',{'features_ms','ae_ms','svm_ms','ae_params'}),fullfile(root,'results','06_runtime.csv'));
% paired Wilcoxon signed-rank over unknown x fold (20 pairs, reps averaged)
T=readtable(fullfile(root,'results','03_openset.csv'),'TextType','string'); dt=unique(T.detector); out={};
for m=["AUROC","TPR","FPR","BalAcc","OpenF1","OSCR"]
  G=groupsummary(T,{'detector','unknown','fold'},'mean',m); g=@(k)sortrows(G(G.detector==k,:),{'unknown','fold'}).("mean_"+m); a=g("Proposed");
  for k=dt', if k=="Proposed", continue, end, b=g(k); out(end+1,:)={m,k,mean(a),mean(b),mean(a-b),signrank(a,b)}; end %#ok<AGROW>
end
Q=cell2table(out,'VariableNames',{'metric','baseline','proposed','other','diff','p'}); writetable(Q,fullfile(root,'results','06_wilcoxon.csv')); disp(Q(ismember(Q.metric,["FPR","TPR","OpenF1","AUROC"]),:))
end
function B=ae_bank_f(X,D,terr,o,rep,f,kc)
ok=D.run<=5&ismember(D.terrain,terr); B.terr=terr; for j=1:5, B.y{j}=D.terrain(ok&D.run==j); end
for c=kc, own=ok&D.terrain==terr(c); B.M{c}=ens_fit(X(own&D.run~=f,:),o,1e5*rep+1e3*c+10*f);
  for j=setdiff(1:5,f), M=ens_fit(X(own&D.run~=f&D.run~=j,:),o,1e5*rep+1e3*c+100*min(f,j)+10*max(f,j)); [s.E,s.D]=ens_resid(M,X(ok&D.run==j,:)); B.in{c,f,j}=s; end, end
end
