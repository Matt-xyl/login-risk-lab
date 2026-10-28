% Base MATLAB. Run in this folder: run_lab
% A direct loop translation of risk_model.py, including the held-out split.
clear; clc;
root=fileparts(fileparts(mfilename('fullpath')));
data=readtable(fullfile(root,'data','synthetic_windows.csv'),'TextType','string');
train=data(data.split=="train",:);
validation=data(data.split=="validation",:);
test=data(data.split=="test",:);
w1=0; w2=0; history=zeros(501,4);
for step=0:499
    [loss,g1,g2]=loss_gradient(train,w1,w2);
    history(step+1,:)=[step,loss,w1,w2];
    w1=w1-.1*g1; w2=w2-.1*g2;
end
history(501,:)=[500,loss_gradient(train,w1,w2),w1,w2];
bestCost=inf; threshold=.2;
for value=[.2,.35,.5,.65,.8]
    prediction=get_scores(validation,w1,w2)>=value;
    fp=sum(prediction & validation.label==0);
    fn=sum(~prediction & validation.label==1);
    cost=fp+5*fn;
    if cost<bestCost
        bestCost=cost; threshold=value;
    end
end
p=get_scores(test,w1,w2); prediction=p>=threshold;
tp=sum(prediction & test.label==1); fp=sum(prediction & test.label==0);
tn=sum(~prediction & test.label==0); fn=sum(~prediction & test.label==1);
reference=jsondecode(fileread(fullfile(root,'examples','report_reference.json')));
assert(abs(w1-reference.weights(1))<1e-9);
assert(abs(w2-reference.weights(2))<1e-9);
assert(threshold==reference.threshold);
assert(all([tp,fp,tn,fn]==[reference.test_model.tp,reference.test_model.fp,...
    reference.test_model.tn,reference.test_model.fn]));
fprintf('w1=%.10f w2=%.10f threshold=%.2f\n',w1,w2,threshold);
fprintf('Held-out TP=%d FP=%d TN=%d FN=%d\n',tp,fp,tn,fn);
figure; plot(history(:,1),history(:,2),'LineWidth',1.5);
xlabel('Update'); ylabel('Training loss'); title('Gradient descent'); grid on;
[W1,W2]=meshgrid(linspace(-1,4,45)); Z=zeros(size(W1));
for i=1:numel(W1)
    Z(i)=loss_gradient(train,W1(i),W2(i));
end
figure; contour(W1,W2,Z,25); hold on;
plot(history(:,3),history(:,4),'r-','LineWidth',1.5);
xlabel('w1'); ylabel('w2'); title('Two-variable loss and optimization path');
disp('MATLAB parity checks passed when this script reaches this line.');

function p=sigmoid(z)
    if z>=0
        p=1/(1+exp(-z));
    else
        value=exp(z); p=value/(1+value);
    end
end

function [loss,g1,g2]=loss_gradient(rows,w1,w2)
    total=0; g1=0; g2=0;
    for i=1:height(rows)
        x1=rows.failures(i)/10; x2=rows.accounts(i)/5;
        y=rows.label(i); z=-3+w1*x1+w2*x2;
        p=sigmoid(z);
        total=total+max(z,0)-y*z+log1p(exp(-abs(z)));
        g1=g1+(p-y)*x1; g2=g2+(p-y)*x2;
    end
    n=height(rows);
    loss=total/n+.02*(w1*w1+w2*w2)/2;
    g1=g1/n+.02*w1; g2=g2/n+.02*w2;
end

function p=get_scores(rows,w1,w2)
    p=zeros(height(rows),1);
    for i=1:height(rows)
        p(i)=sigmoid(-3+w1*rows.failures(i)/10+w2*rows.accounts(i)/5);
    end
end
