function u=base_run(name,X,D,kn,terr,f,M,alpha,seed)
% score of run f; threshold from inner leave-one-run-out, same smoothing as the proposed model
ok=ismember(D.terrain,terr)&D.run<=5; tr=ok&ismember(D.terrain,kn)&D.run~=f; cal=[];
for j=setdiff(1:5,f)
    i=tr&D.run~=j; h=base_fit(name,X(i,:),D.terrain(i),seed+j); t=tr&D.run==j; cal=[cal;smooth_runs(h(X(t,:)),D.terrain(t),M)]; %#ok<AGROW>
end
so=sort(cal); n=numel(so); th=so(min(n,ceil((n+1)*(1-alpha))));
h=base_fit(name,X(tr,:),D.terrain(tr),seed); t=ok&D.run==f; u=smooth_runs(h(X(t,:)),D.terrain(t),M)-th;
end
