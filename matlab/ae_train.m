function net = ae_train(X, o, seed)
% Small fully connected AE (d-h-z-h-d), Adam, MSE. Plain matrix code so that
% hundreds of models for the nested run-wise protocol train in minutes.
rs=RandStream('mt19937ar','Seed',seed); [n,d]=size(X); X=X';
sz=[d o.h o.z o.h d]; L=4;
for l=1:L
    r=sqrt(6/(sz(l)+sz(l+1))); W{l}=(2*rand(rs,sz(l+1),sz(l))-1)*r; b{l}=zeros(sz(l+1),1); %#ok<AGROW>
    mW{l}=0*W{l}; vW{l}=0*W{l}; mb{l}=0*b{l}; vb{l}=0*b{l}; %#ok<AGROW>
end
t=0; B=32; act=[true ~o.linlat true false];
nb=max(1,floor(n/B));
for ep=1:o.epochs
    p=randperm(rs,n);
    for k=1:nb
        x=X(:,p((k-1)*B+1:min(k*B,n))); m=size(x,2); A=cell(1,L+1); A{1}=x; if o.noise>0, A{1}=x+o.noise*randn(rs,size(x)); end, Z=cell(1,L);
        for l=1:L, Z{l}=W{l}*A{l}+b{l}; A{l+1}=Z{l}; if act(l), A{l+1}=max(Z{l},0); end, end
        g=(A{L+1}-x)/(m); t=t+1;
        for l=L:-1:1
            if act(l), g=g.*(Z{l}>0); end
            gW=g*A{l}'+o.l2*W{l}; gb=sum(g,2); g=W{l}'*g;
            mW{l}=.9*mW{l}+.1*gW; vW{l}=.999*vW{l}+.001*gW.^2; mb{l}=.9*mb{l}+.1*gb; vb{l}=.999*vb{l}+.001*gb.^2;
            lr=o.lr*sqrt(1-.999^t)/(1-.9^t);
            W{l}=W{l}-lr*mW{l}./(sqrt(vW{l})+1e-8); b{l}=b{l}-lr*mb{l}./(sqrt(vb{l})+1e-8);
        end
    end
end
net.W=W; net.b=b; net.act=act;
end
