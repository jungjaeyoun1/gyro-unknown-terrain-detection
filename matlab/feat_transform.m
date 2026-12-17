function X=feat_transform(X,mode)
% 'log': log-compress heavy-tailed features (relative band powers, RMS, kurtosis)
if strcmp(mode,'raw'), return, end
for k=0:27:size(X,2)-27
    b=k+[1:4 8:11 15:18]; X(:,b)=log(X(:,b)+1e-3); m=k+(22:27); X(:,m)=log(X(:,m)+1e-6);
end
end
