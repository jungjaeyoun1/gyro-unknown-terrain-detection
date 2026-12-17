function D = build_features(runs, cfg)
% Sliding-window features. Every window keeps its run id so that splits can be made by run.
% cfg.win, cfg.step [s], cfg.t0, cfg.t1 [s], cfg.sensor = 'gyro'|'acc'|'both'
D.X=[]; D.terrain=strings(0,1); D.run=[]; D.tstart=[]; D.raw={};
for i=1:numel(runs)
    r=runs(i); Fs=1/mean(diff(r.t)); id=r.t>=cfg.t0 & r.t<=cfg.t1;
    switch cfg.sensor
        case 'gyro', S=r.gyro(id,:);
        case 'acc',  S=r.acc(id,:)-mean(r.acc(id,:));   % remove gravity offset
        case 'both', S=[r.gyro(id,:) r.acc(id,:)-mean(r.acc(id,:))];
    end
    L=round(cfg.win*Fs); H=round(cfg.step*Fs); st=1:H:(size(S,1)-L+1);
    F=[];
    for s=st
        W=S(s:s+L-1,:); f=[];
        for a=1:3:size(W,2), f=[f tri_features(W(:,a:a+2),Fs)]; end %#ok<AGROW>
        F=[F;f]; D.raw{end+1,1}=W; %#ok<AGROW>
    end
    n=numel(st);
    D.X=[D.X;F]; D.terrain=[D.terrain;repmat(string(r.terrain),n,1)];
    D.run=[D.run;repmat(r.run,n,1)]; D.tstart=[D.tstart;(st'-1)/Fs+cfg.t0];
end
end

function f=tri_features(W,Fs)
% 7 spectral x 3 axes, then RMS/kurtosis x 3 axes  (27-D)
L=min(256,size(W,1)); L=L-mod(L,2); nfft=max(256,2^nextpow2(L));
[P,fr]=pwelch(W,hamming(L),round(L/2),nfft,Fs); sp=[]; tm=[];
df=fr(2)-fr(1);
for a=1:3
    p=P(:,a); E=sum(p)*df+1e-10;
    b=@(lo,hi) sum(p(fr>=lo&fr<hi))*df/E;
    c=sum(fr.*p)*df/E; sd=sqrt(sum((fr-c).^2.*p)*df/E);
    q=p/(sum(p)+1e-10); H=-sum(q.*log(q+1e-10))*df;
    sp=[sp b(0,5) b(5,15) b(15,25) b(25,50) c sd H]; %#ok<AGROW>
    x=W(:,a); s=std(x); k=0; if s>=1e-10, k=mean(((x-mean(x))/s).^4); end
    tm=[tm sqrt(mean(x.^2)) k]; %#ok<AGROW>
end
f=[sp tm];
end
