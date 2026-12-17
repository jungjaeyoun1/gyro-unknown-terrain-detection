function [cfg,o,d,terr]=final_cfg()
% Final model. Chosen with the known-terrain-only criterion of s02_select.m
[cfg,o]=default_cfg(); cfg.feat='log'; o.scale='zscore';
d=struct('white','none','shr',0,'norm','run','fuse','sum','K',5,'M',8,'loo',false);
terr=["asp","bipo","humji","grass"];
end
