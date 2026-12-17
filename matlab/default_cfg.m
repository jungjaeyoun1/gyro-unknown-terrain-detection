function [cfg,o]=default_cfg()
cfg=struct('win',2,'step',0.25,'t0',21,'t1',40,'sensor','gyro');
% baseline AE: h=14, z=4, ReLU latent, min-max scaled raw features, no input noise
o=struct('h',14,'z',4,'K',5,'epochs',150,'lr',1e-3,'l2',1e-4,'linlat',false,'noise',0,'scale','minmax');
end
