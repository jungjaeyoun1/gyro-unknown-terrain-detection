function B = ae_bank(X,D,terr,o,rep)
% All AE ensembles needed by the nested run-wise protocol, evaluated once.
% B.out{c,f}        : ensemble of class c trained without run f, evaluated on run f (all terrains)
% B.in{c,f,j}       : trained without runs f and j, evaluated on run j (all terrains)  -> held-out statistics
% B.tr{c,f}         : resubstitution output of B.out models on their own training windows
n=numel(terr); B.out=cell(n,5); B.in=cell(n,5,5); B.tr=cell(n,5); ok=D.run<=5&ismember(D.terrain,terr);
for c=1:n
    own=ok&D.terrain==terr(c);
    for f=1:5
        M=ens_fit(X(own&D.run~=f,:),o,1e5*rep+1e3*c+10*f); B.out{c,f}=pk(M,X(ok&D.run==f,:)); B.tr{c,f}=pk(M,X(own&D.run~=f,:));
        for j=f+1:5
            M=ens_fit(X(own&D.run~=f&D.run~=j,:),o,1e5*rep+1e3*c+100*f+10*j);
            B.in{c,f,j}=pk(M,X(ok&D.run==j,:)); B.in{c,j,f}=pk(M,X(ok&D.run==f,:));
        end
    end
end
for f=1:5, B.y{f}=D.terrain(ok&D.run==f); end, B.terr=terr;
end
function s=pk(M,X), [s.E,s.D]=ens_resid(M,X); s.E=single(s.E); s.D=single(s.D); end
