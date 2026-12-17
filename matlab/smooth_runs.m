function u=smooth_runs(u,y,M)
% causal moving average over M consecutive windows of the same drive
if M>1, for t=unique(y)', i=y==t; u(i,:)=movmean(u(i,:),[M-1 0],1); end, end
end
