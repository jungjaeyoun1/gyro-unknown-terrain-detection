function [yh,m]=svm_fitpred(X,y,Xt,seed)
% RBF-SVM, one-vs-one ECOC, z-score from training windows
rng(seed); mu=mean(X); sg=std(X); sg(sg==0)=1;
m=fitcecoc((X-mu)./sg,y,'Learners',templateSVM('KernelFunction','rbf','KernelScale','auto')); yh=string(predict(m,(Xt-mu)./sg));
end
