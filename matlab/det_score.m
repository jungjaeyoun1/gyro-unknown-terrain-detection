function [u,ui,yi] = det_score(B,f,kc,d)
% Novelty score of run f given known classes kc, using only runs ~= f for every fitted quantity.
% d.white : 'none' mean squared residual | 'diag' / 'full' residual normalised by held-out-run (co)variance
% d.norm  : 'run' (held-out runs) or 'train' (resubstitution) reference statistics
% d.fuse  : 'recon' | 'mahal' | 'max' | 'sum'      d.K ensemble size    d.M causal averaging length (windows)
% d.shr: shrinkage of the residual covariance towards its diagonal
% d.loo: calibration run j is excluded from the statistics that normalise its own scores
% u  : score on run f (cols = known classes, before class-min);  ui/yi: same on inner held-out runs (cell per j)
J=setdiff(1:5,f); n=numel(kc); U=[]; ui=cell(1,5); yi=B.y;
for a=1:n
    c=kc(a); er=[]; dr=[]; gr=[];
    if strcmp(d.norm,'run')
        for j=J, s=B.in{c,f,j}; i=B.y{j}==B.terr(c); e=ebar(s,d.K); er=[er;e(i,:)]; dr=[dr;lD(s,i,d.K)]; gr=[gr;j*ones(nnz(i),1)]; end %#ok<AGROW>
    else, s=B.tr{c,f}; er=ebar(s,d.K); dr=lD(s,true(size(er,1),1),d.K); gr=ones(size(er,1),1);
    end
    g=mkscore(er,dr,d);
    U(:,a)=g(B.out{c,f}); %#ok<AGROW>
    for j=J
        if d.loo, gj=mkscore(er(gr~=j,:),dr(gr~=j),d); else, gj=g; end   % run j never normalises its own scores
        ui{j}(:,a)=gj(B.in{c,f,j});
    end
end
u=U;
end
function g=mkscore(er,dr,d)
p=size(er,2); S=er'*er/size(er,1);
switch d.white, case 'none', P=eye(p)/p; case 'diag', P=diag(1./(diag(S)+1e-6))/p; case 'full', S=(1-d.shr)*S+d.shr*diag(diag(S))+1e-6*eye(p); P=inv(S)/p; end
lr=log(q(er,P)+1e-12); mr=mean(lr); sr=std(lr); md=mean(dr); sd=std(dr);
g=@(s)fuse((log(q(ebar(s,d.K),P)+1e-12)-mr)/sr,(lD(s,true(size(s.D,1),1),d.K)-md)/sd,d.fuse);
end
function e=ebar(s,K), e=double(mean(s.E(:,:,1:K),3)); end
function v=lD(s,i,K), v=log(double(mean(s.D(i,1:K),2))+1e-6); end
function v=q(e,P), v=sum((e*P).*e,2); end
function s=fuse(r,m,t)
switch t, case 'recon', s=r; case 'mahal', s=m; case 'max', s=max(r,m); case 'sum', s=(r+m)/2; end
end
