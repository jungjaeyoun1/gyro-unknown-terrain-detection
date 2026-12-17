function m = osr_metrics(u,yt,yp,known)
% u novelty score (u>0 rejected), yt true terrain, yp closed-set prediction. Unknown = ~ismember(yt,known)
yt=string(yt); yp=string(yp); isu=~ismember(yt,known); rej=u>0; pos=u(isu); neg=u(~isu);
m.AUROC=100*auc(neg,pos); [~,~,~,ap]=perfcurve(isu,u,true,'XCrit','reca','YCrit','prec'); m.AUPR=100*ap;
sp=sort(pos); m.FPR95=100*mean(neg>=sp(max(1,floor(.05*numel(sp))+1)));   % known rejected when 95% of unknown are detected
m.TPR=100*mean(rej(isu)); m.FPR=100*mean(rej(~isu)); m.BalAcc=(m.TPR+100-m.FPR)/2;
ok=yp==yt; m.ClosedAcc=100*mean(ok(~isu)); m.CCR=100*mean(ok(~isu)&~rej(~isu));
F=yp; F(rej)="unk"; T=yt; T(isu)="unk"; m.OpenF1=macroF1(T,F,[known(:);"unk"]); m.OpenAcc=100*mean(F==T);
% OSCR: correct-classification rate vs. rate of unknown accepted
th=sort(u); ccr=arrayfun(@(t)mean(ok(~isu)&neg<=t),th); fa=arrayfun(@(t)mean(pos<=t),th); m.OSCR=100*trapz([0;fa;1],[0;ccr;ccr(end)]);
end
function a=auc(n,p), r=tiedrank([n;p]); a=(sum(r(numel(n)+1:end))-numel(p)*(numel(p)+1)/2)/(numel(n)*numel(p)); end
