function [E,D] = ens_resid(M,X)
% E: N x d x K residuals (scaled units), D: N x K latent Mahalanobis distances
Xn=(X-M.mn)./M.rg; K=numel(M.net); E=zeros([size(X) K]); D=zeros(size(X,1),K);
for k=1:K
    [~,Z,E(:,:,k)]=ae_scores(M.net{k},Xn); e=Z-M.mu{k}; D(:,k)=sqrt(max(sum((e*M.Si{k}).*e,2),0));
end
end
