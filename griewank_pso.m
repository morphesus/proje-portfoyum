clc;
clear;
close all;

%% ========================================================================
%  BÖLÜM 1: GRIEWANK FONKSİYONUNUN 3D GÖRSELLEŞTİRİLMESİ (2D kesit)
%% ========================================================================
fprintf('\n=== GRIEWANK FONKSİYONU 3D GÖRSELLEŞTİRME ===\n');

x1_range = linspace(-600, 600, 100);
x2_range = linspace(-600, 600, 100);
[X1, X2] = meshgrid(x1_range, x2_range);

Z = zeros(size(X1));
for i = 1:size(X1,1)
    for j = 1:size(X1,2)
        Z(i,j) = griewank([X1(i,j), X2(i,j)]);
    end
end

figure('Position',[100 100 1400 600]);

subplot(1,2,1);
surf(X1, X2, Z, 'EdgeColor','none');
xlabel('x_1','FontWeight','bold');
ylabel('x_2','FontWeight','bold');
zlabel('f(x_1,x_2)','FontWeight','bold');
title('Griewank Fonksiyonu - 3D Görünüm','FontWeight','bold');
colorbar;
colormap jet;
view(45,30);
grid on;
lighting gouraud;
camlight;

subplot(1,2,2);
contourf(X1, X2, Z, 30);
xlabel('x_1','FontWeight','bold');
ylabel('x_2','FontWeight','bold');
title('Griewank Fonksiyonu - Contour','FontWeight','bold');
colorbar;
hold on;
plot(0,0,'r*','MarkerSize',20,'LineWidth',3);
text(80,80,'Global Minimum (0,0)','Color','r','FontWeight','bold');
hold off;

saveas(gcf,'griewank_3d_visualization.png');

%% ========================================================================
%  BÖLÜM 2: PSO OPTİMİZASYONU
%% ========================================================================
fprintf('\n=== PSO OPTİMİZASYONU BAŞLIYOR ===\n');

num_particles = 50;
max_iter = 300;
w = 0.7;
c1 = 1.5;
c2 = 1.5;
num_runs = 10;
dims = [10 30];

Results = zeros(length(dims),4);

for d_idx = 1:length(dims)
    d = dims(d_idx);
    fprintf('\n=== %d BOYUT ===\n', d);
    
    best_values = zeros(num_runs,1);
    all_histories = zeros(num_runs,max_iter);
    
    for run = 1:num_runs
        
        lb = -600;
        ub = 600;
        v_max = 0.2*(ub-lb);
        
        pos = lb + (ub-lb).*rand(num_particles,d);
        vel = zeros(num_particles,d);
        
        pbest = pos;
        pbest_val = zeros(num_particles,1);
        for i = 1:num_particles
            pbest_val(i) = griewank(pos(i,:));
        end
        
        [gbest_val,idx] = min(pbest_val);
        gbest = pbest(idx,:);
        
        best_history = zeros(max_iter,1);
        
        for iter = 1:max_iter
            for i = 1:num_particles
                r1 = rand(1,d);
                r2 = rand(1,d);
                
                vel(i,:) = w*vel(i,:) ...
                         + c1*r1.*(pbest(i,:)-pos(i,:)) ...
                         + c2*r2.*(gbest-pos(i,:));
                     
                vel(i,:) = max(min(vel(i,:),v_max),-v_max);
                pos(i,:) = pos(i,:) + vel(i,:);
                pos(i,:) = max(min(pos(i,:),ub),lb);
                
                val = griewank(pos(i,:));
                if val < pbest_val(i)
                    pbest(i,:) = pos(i,:);
                    pbest_val(i) = val;
                end
            end
            
            [current_best,idx] = min(pbest_val);
            if current_best < gbest_val
                gbest_val = current_best;
                gbest = pbest(idx,:);
            end
            
            best_history(iter) = gbest_val;
        end
        
        best_values(run) = gbest_val;
        all_histories(run,:) = best_history;
        
        % >>> EKLENEN KISIM (SADECE ÇIKTI) <<<
        fprintf('  Deneme %d -> f(gbest) = %.6f\n', run, gbest_val);
        fprintf('  gbest = [ ');
        fprintf('%.4f ', gbest);
        fprintf(']\n');
    end
    
    Results(d_idx,1) = min(best_values);
    Results(d_idx,2) = max(best_values);
    Results(d_idx,3) = mean(best_values);
    Results(d_idx,4) = std(best_values);
    
    figure;
    mean_hist = mean(all_histories,1);
    [~,best_i] = min(all_histories(:,end));
    [~,worst_i] = max(all_histories(:,end));
    
    semilogy(mean_hist,'b','LineWidth',2.5); hold on;
    semilogy(all_histories(best_i,:),'g--','LineWidth',1.5);
    semilogy(all_histories(worst_i,:),'r:','LineWidth',1.5);
    
    xlabel('İterasyon','FontWeight','bold');
    ylabel('En İyi Fitness (log)','FontWeight','bold');
    title(['PSO Yakınsama - ',num2str(d),' Boyut']);
    legend('Ortalama','En İyi','En Kötü');
    grid on;
    
    saveas(gcf,sprintf('pso_convergence_%dd.png',d));
end

ResultsTable = table(dims',Results(:,1),Results(:,2),Results(:,3),Results(:,4), ...
    'VariableNames',{'Boyut','EnIyi','EnKotu','Ortalama','StdSapma'});
disp(ResultsTable);

fprintf('\n=== TÜM İŞLEMLER TAMAMLANDI ===\n');

%% ========================================================================
%  GRIEWANK FONKSİYONU
%% ========================================================================
function y = griewank(x)
    d = length(x);
    sum_term = 0;
    prod_term = 1;
    for i = 1:d
        sum_term = sum_term + x(i)^2 / 4000;
        prod_term = prod_term * cos(x(i)/sqrt(i));
    end
    y = sum_term - prod_term + 1;
end
