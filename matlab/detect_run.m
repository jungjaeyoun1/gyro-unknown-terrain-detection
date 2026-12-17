function [u,pa] = detect_run(B,f,kc,d,alpha)
% final decision score (u>0 -> unknown) and pseudo-unknown AUROC computed from known terrains only
[U,ui,yi]=det_score(B,f,kc,d); kn=B.terr(kc); n=numel(kc); cal=[]; pa=[];
for j=setdiff(1:5,f)
    V=smooth_runs(min(ui{j},[],2),yi{j},d.M); cal=[cal;V(ismember(yi{j},kn))]; %#ok<AGROW>
    for a=1:n, W=smooth_runs(min(ui{j}(:,setdiff(1:n,a)),[],2),yi{j},d.M); pa(end+1)=auc(W(ismember(yi{j},kn(setdiff(1:n,a)))),W(yi{j}==kn(a))); end %#ok<AGROW>
end
so=sort(cal); m=numel(so); th=so(min(m,ceil((m+1)*(1-alpha)))); u=smooth_runs(min(U,[],2),B.y{f},d.M)-th;
pa=mean(pa);   % averaged per held-out run, so differently normalised runs are never pooled
end
function a=auc(n,p), r=tiedrank([n;p]); a=(sum(r(numel(n)+1:end))-numel(p)*(numel(p)+1)/2)/(numel(n)*numel(p)); end
