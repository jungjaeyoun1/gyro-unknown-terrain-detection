function s05_ablation()
% A: cumulative path baseline -> proposed; B: leave-one-component-out; C: sensitivity; D: sensor/features/window
root=fileparts(fileparts(mfilename('fullpath'))); load(fullfile(root,'data','imu_runs.mat'),'runs');
[cfg,o,d,terr]=final_cfg(); [~,oc]=default_cfg(); J={};
add=@(g,n,c,fs,fm,oo,dd,al)struct('g',g,'n',n,'cfg',c,'sub',fs,'feat',fm,'o',oo,'d',dd,'al',al); S=@(s,varargin)setf(s,varargin{:}); all=[];
d0=S(d,'norm','train','M',1);
J{end+1}=add('A','1 baseline, train calib.',cfg,all,'raw',oc,d0,.05);
J{end+1}=add('A','2 + log z-score features',cfg,all,'log',o,d0,.05);
J{end+1}=add('A','3 + cross-run calibration',cfg,all,'log',o,S(d,'M',1),.05);
J{end+1}=add('A','4 + temporal integration (full)',cfg,all,'log',o,d,.05);
J{end+1}=add('B','full',cfg,all,'log',o,d,.05);
J{end+1}=add('B','w/o log features',cfg,all,'raw',o,d,.05);
J{end+1}=add('B','w/o latent Mahalanobis',cfg,all,'log',o,S(d,'fuse','recon'),.05);
J{end+1}=add('B','w/o reconstruction error',cfg,all,'log',o,S(d,'fuse','mahal'),.05);
J{end+1}=add('B','w/o ensemble (K=1)',cfg,all,'log',S(o,'K',1),S(d,'K',1),.05);
J{end+1}=add('B','w/o cross-run calibration',cfg,all,'log',o,S(d,'norm','train'),.05);
J{end+1}=add('B','w/o temporal integration',cfg,all,'log',o,S(d,'M',1),.05);
J{end+1}=add('B','strict LOO calibration',cfg,all,'log',o,S(d,'loo',true),.05);
J{end+1}=add('B','with residual whitening',cfg,all,'log',o,S(d,'white','full','shr',.2),.05);
for m=[1 2 4 8 12 16], J{end+1}=add('C-M',num2str(m),cfg,all,'log',o,S(d,'M',m),.05); end %#ok<AGROW>
for a=[.01 .02 .05 .1 .15 .2], J{end+1}=add('C-alpha',num2str(a),cfg,all,'log',o,d,a); J{end+1}=add('C-alpha-train',num2str(a),cfg,all,'log',o,S(d,'norm','train'),a); end %#ok<AGROW>
for z=[2 4 8 12], J{end+1}=add('C-z',num2str(z),cfg,all,'log',S(o,'z',z),d,.05); end %#ok<AGROW>
for w=[1 1.5 2 3 4], J{end+1}=add('D-win',num2str(w),S(cfg,'win',w),all,'log',o,d,.05); end %#ok<AGROW>
fr=1:21; 
J{end+1}=add('D-feat','spectral only',cfg,fr,'log',o,d,.05); J{end+1}=add('D-feat','time only',cfg,22:27,'log',S(o,'h',5,'z',2),d,.05);
for x=1:3, nm='xyz'; J{end+1}=add('D-feat',['axis ' nm(x)],cfg,[(x-1)*7+(1:7) 20+2*x 21+2*x],'log',S(o,'h',7,'z',3),d,.05); end %#ok<AGROW>
J{end+1}=add('D-sensor','gyro',cfg,all,'log',o,d,.05); J{end+1}=add('D-sensor','accelerometer',S(cfg,'sensor','acc'),all,'log',o,d,.05); J{end+1}=add('D-sensor','gyro+acc',S(cfg,'sensor','both'),all,'log',S(o,'h',28,'z',8),d,.05);
P=cell(1,numel(J)); nrep=3; tic
parfor i=1:numel(J)
    q=J{i}; D=build_features(runs,q.cfg); X=feat_transform(D.X,q.feat); if ~isempty(q.sub), X=X(:,q.sub); end, rows={};
    for r=1:nrep, B=ae_bank(X,D,terr,q.o,r);
        for un=1:4, kc=setdiff(1:4,un); kn=terr(kc);
            for f=1:5, ok=ismember(D.terrain,terr)&D.run<=5; te=ok&D.run==f; tr=ok&ismember(D.terrain,kn)&D.run~=f; %#ok<PFBNS>
                yp=svm_fitpred(X(tr,:),D.terrain(tr),X(te,:),f); u=detect_run(B,f,kc,q.d,q.al);
                rows{end+1}=[table(string(q.g),string(q.n),r,terr(un),f,'VariableNames',{'group','variant','rep','unknown','fold'}) struct2table(osr_metrics(u,D.terrain(te),yp,kn))];
            end, end, end
    P{i}=vertcat(rows{:});
end
T=vertcat(P{:}); writetable(T,fullfile(root,'results','05_ablation.csv')); fprintf('%.0fs\n',toc);
v={'AUROC','AUPR','TPR','FPR','BalAcc','ClosedAcc','OpenF1','OSCR'}; G=groupsummary(T,{'group','variant'},'mean',v); G.Properties.VariableNames=strrep(G.Properties.VariableNames,'mean_',''); G.GroupCount=[]; disp(G)
G=groupsummary(T(T.unknown=="grass",:),{'group','variant'},'mean',v); G.Properties.VariableNames=strrep(G.Properties.VariableNames,'mean_',''); G.GroupCount=[]; disp('Field only'); disp(G(ismember(G.group,["A","B"]),:))
end
function s=setf(s,varargin), for i=1:2:numel(varargin), s.(varargin{i})=varargin{i+1}; end, end
