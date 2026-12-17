function [R,D] = ens_score(M,X)
% N x K reconstruction errors and latent Mahalanobis distances
Xn=(X-M.mn)./M.rg; K=numel(M.net); R=zeros(size(X,1),K); D=R;
for k=1:K
    [R(:,k),Z]=ae_scores(M.net{k},Xn); e=Z-M.mu{k}; D(:,k)=sqrt(max(sum((e*M.Si{k}).*e,2),0));
end
end
