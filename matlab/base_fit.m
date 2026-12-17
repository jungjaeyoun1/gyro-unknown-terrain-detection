function h=base_fit(name,X,y,seed)
% baseline novelty scores, larger = more novel (X already log-compressed)
rng(seed); mu=mean(X); sg=std(X); sg(sg==0)=1; z=@(x)(x-mu)./sg; Z=z(X); C=unique(y);
switch name
    case 'OCSVM', m=fitcsvm(Z,ones(size(Z,1),1),'KernelFunction','rbf','KernelScale','auto','Nu',0.05); h=@(x)-sc1(m,z(x));
    case 'iForest', m=iforest(Z,'NumLearners',100); h=@(x)iso(m,z(x));
    case 'LOF', m=lof(Z,'NumNeighbors',20); h=@(x)iso(m,z(x));
    case 'kNN', h=@(x)mean(pdist2(Z,z(x),'euclidean','Smallest',5),1)';
    case 'Mahalanobis'
        S=0; for c=1:numel(C), q=Z(y==C(c),:); mm(c,:)=mean(q); S=S+(size(q,1)-1)*cov(q); end %#ok<AGROW>
        S=S/(size(Z,1)-numel(C))+1e-2*eye(size(Z,2)); h=@(x)min(pdist2(z(x),mm,'mahalanobis',S),[],2);
    case 'PCA', [V,e]=eig(cov(Z),'vector'); [~,i]=sort(e,'descend'); V=V(:,i(1:4)); h=@(x)mean((z(x)-z(x)*(V*V')).^2,2);
    case {'AE-pooled','AE-pooled+MD'}
        [~,o]=final_cfg(); M=ens_fit(X,o,seed*13); [R,A]=es(M,X); h=@(x)pooled(M,x,mean(R),std(R),mean(A),std(A),endsWith(name,'MD'));
    case 'SVM-MSP', m=fitcecoc(Z,y,'Learners',templateSVM('KernelFunction','rbf','KernelScale','auto'),'FitPosterior',true); h=@(x)msp(m,z(x));
    case 'MLP-MSP', m=fitcnet(Z,y,'LayerSizes',[32 16],'Lambda',1e-4); h=@(x)msp2(m,z(x));
end
end
function s=sc1(m,x), [~,s]=predict(m,x); end
function s=iso(m,x), [~,s]=isanomaly(m,x); end
function s=msp(m,x), [~,~,~,p]=predict(m,x); s=1-max(p,[],2); end
function s=msp2(m,x), [~,p]=predict(m,x); s=1-max(p,[],2); end
function [r,a]=es(M,x), [E,A]=ens_resid(M,x); r=log(mean(mean(E,3).^2,2)+1e-12); a=log(mean(A,2)+1e-6); end
function s=pooled(M,x,ma,sa,mb,sb,md), [r,a]=es(M,x); s=(r-ma)/sa; if md, s=(s+(a-mb)/sb)/2; end, end
