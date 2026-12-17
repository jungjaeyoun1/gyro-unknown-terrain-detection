function M = ens_fit(X,o,seed0)
% class-conditional AE ensemble: scaling fitted on the class + K AEs + latent Gaussian of training codes
if strcmp(o.scale,'minmax'), M.mn=min(X,[],1); M.rg=max(X,[],1)-M.mn; else, M.mn=mean(X); M.rg=std(X); end
M.rg(M.rg==0)=1; Xn=(X-M.mn)./M.rg;
for k=1:o.K
    M.net{k}=ae_train(Xn,o,seed0+k); [~,Z]=ae_scores(M.net{k},Xn);
    M.mu{k}=mean(Z,1); M.Si{k}=inv(cov(Z)+1e-6*eye(size(Z,2)));
end
end
