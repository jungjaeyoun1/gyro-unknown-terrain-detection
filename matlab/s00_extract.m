function s00_extract(srcDir)
% ROS2 bag -> data/imu_runs.mat  (t, gyro[rad/s], acc[m/s^2] per run)
% srcDir: folder with one ROS 2 bag folder per drive (asp1, bipo1, ...)
root = fileparts(fileparts(mfilename('fullpath')));
d = dir(srcDir); d = d([d.isdir] & ~startsWith({d.name},'.'));
runs = struct('name',{},'terrain',{},'run',{},'t',{},'gyro',{},'acc',{});
for i=1:numel(d)
    bag = ros2bagreader(fullfile(srcDir,d(i).name));
    m = readMessages(select(bag,"Topic","/vectornav/imu"));
    n=numel(m); t=zeros(n,1); g=zeros(n,3); a=zeros(n,3);
    for k=1:n
        h=m{k}; t(k)=double(h.header.stamp.sec)+double(h.header.stamp.nanosec)*1e-9;
        g(k,:)=[h.angular_velocity.x h.angular_velocity.y h.angular_velocity.z];
        a(k,:)=[h.linear_acceleration.x h.linear_acceleration.y h.linear_acceleration.z];
    end
    nm=d(i).name; tok=regexp(nm,'^([a-z]+)(\d+)$','tokens','once');
    runs(end+1)=struct('name',nm,'terrain',tok{1},'run',str2double(tok{2}),'t',t-t(1),'gyro',g,'acc',a); %#ok<AGROW>
    dt=diff(t);
    fprintf('%-8s n=%d dur=%.1f Fs=%.2f maxgap=%.3f mindt=%.4f | rms gyro 0-10:%.3f 10-21:%.3f 21-40:%.3f 40-end:%.3f\n',nm,n,t(end)-t(1),1/mean(dt),max(dt),min(dt), ...
      r(g,t-t(1),0,10),r(g,t-t(1),10,21),r(g,t-t(1),21,40),r(g,t-t(1),40,99));
end
save(fullfile(root,'data','imu_runs.mat'),'runs');
end
function v=r(g,t,a,b), x=g(t>=a&t<b,:); v=sqrt(mean(sum((x-mean(x)).^2,2))); end
