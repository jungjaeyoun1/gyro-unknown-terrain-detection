function f=macroF1(T,P,C)
for i=1:numel(C), tp=sum(T==C(i)&P==C(i)); v(i)=2*tp/max(1,sum(T==C(i))+sum(P==C(i))); end %#ok<AGROW>
f=100*mean(v);
end
