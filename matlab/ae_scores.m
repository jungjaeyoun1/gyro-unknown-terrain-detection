function [R,Z,E] = ae_scores(net,X)
% per-sample reconstruction MSE, latent code, residual
A=X';
for l=1:4, A=net.W{l}*A+net.b{l}; if net.act(l), A=max(A,0); end, if l==2, Z=A'; end, end
E=X-A'; R=mean(E.^2,2);
end
