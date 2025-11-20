function michelin_two_spheres_demo()
    % -------------------------------------------------------------
    %  Michelín et al. EPJE (2015) 两球自推进胶体的浓度场 demo
    %  复现解析解: Laplace 方程 + 双球坐标 + Legendre 展开
    %
    %  注意：这里只做论文里的「两球不相交 + 恒定通量」情况
    % -------------------------------------------------------------

    % ---------- 1. 几何参数 ----------
    R1 = 1.0;     % 球1半径
    R2 = 0.7;     % 球2半径
    d  = 2.5;     % 球心距 (必须 >= R1 + R2 才不相交)

    % 活性通量强度 A（论文里是常数通量边界）
    A  = 1.0;

    % Legendre 展开截断阶数
    N  = 20;      % 你可以改大一点看收敛情况

    % ---------- 2. 由几何求双球坐标参数 a, tau+, tau- ----------
    [a, tau_p, tau_m] = solve_bispherical_params(R1, R2, d);
    fprintf('a = %.4f, tau+ = %.4f, tau- = %.4f\n', a, tau_p, tau_m);

    % ---------- 3. 构造线性系统 M x = b ----------
    [M, rhs] = build_system(N, a, tau_p, tau_m, A);

    % ---------- 4. 解出系数 x = [a0..aN, b0..bN]^T ----------
    coeff = M \ rhs;
    a_n = coeff(1:N+1);
    b_n = coeff(N+2:end);

    % ---------- 5. 在 (tau, mu) 网格上重构 c ----------
    Ntau = 200;
    Nmu  = 200;
    tau_min = tau_m - 4;   % 远离球2一些
    tau_max = tau_p + 4;   % 远离球1一些

    tau_vec = linspace(tau_min, tau_max, Ntau);
    mu_vec  = linspace(-1, 1, Nmu);

    [TAU, MU] = meshgrid(tau_vec, mu_vec);   % MU 行对应 mu, TAU 列对应 tau

    C_tau_mu = reconstruct_c(TAU, MU, a, tau_p, tau_m, a_n, b_n, N);

    % ---------- 6. 映射到物理空间 (rho, z) ----------
    [RHO, Z] = bispherical_to_cyl(TAU, MU, a);

    % ---------- 7. 插值到规则网格并画图 ----------
    rho_scatter = RHO(:);
    z_scatter   = Z(:);
    c_scatter   = C_tau_mu(:);

    % 构造一个规则网格，用 griddata 把散点值插值上去
    Nrho_grid = 300;
    Nz_grid   = 300;
    rho_min = min(rho_scatter); rho_max = max(rho_scatter);
    z_min   = min(z_scatter);   z_max   = max(z_scatter);

    rhoq = linspace(rho_min, rho_max, Nrho_grid);
    zq   = linspace(z_min,   z_max,   Nz_grid);
    [RHOq, Zq] = meshgrid(rhoq, zq);

    C_grid = griddata(rho_scatter, z_scatter, c_scatter, RHOq, Zq, 'natural');

    % 画等高线填色图
    figure;
    contourf(RHOq, Zq, C_grid, 40, 'LineColor', 'none');
    axis equal tight;
    xlabel('\rho'); ylabel('z');
    title('Concentration field c(\rho,z) from Michelin EPJE (2015)');
    colorbar;
end

% =====================================================================
%  几何部分：由给定的 R1, R2, d 求双球参数 a, tau+, tau-
% =====================================================================
function [a, tau_p, tau_m] = solve_bispherical_params(R1, R2, d)
    % 论文式 (21):
    %   R1 = a / sinh(tau+)
    %   R2 = -a / sinh(tau-),  tau- < 0
    %   d  = a (coth(tau+) - coth(tau-))
    %
    % 利用恒等式 asinh 和 coth 做简化，可以把问题化成一维方程：
    %   d = sqrt(R1^2 + a^2) + sqrt(R2^2 + a^2)
    % 这是从 (21) 推出来的，你可以自己验证一下推导。

    if d < R1 + R2
        error('几何不满足不相交条件：d < R1 + R2');
    end

    % 定义一维函数 f(a) = sqrt(R1^2 + a^2) + sqrt(R2^2 + a^2) - d
    f = @(aa) sqrt(R1^2 + aa.^2) + sqrt(R2^2 + aa.^2) - d;

    % 简单区间上用 fzero 求根
    a0 = 0.1 * min(R1, R2);
    a1 = max(R1, R2) * 10;

    a = fzero(f, [a0, a1]);

    % 反求 tau+ 和 tau-
    tau_p = asinh(a / R1);   % > 0
    tau_m = -asinh(a / R2);  % < 0
end

% =====================================================================
%  用边界条件 (29) 构造线性系统 M x = rhs
%  x = [a_0,...,a_N, b_0,...,b_N]^T
% =====================================================================
function [M, rhs] = build_system(N, a, tau_p, tau_m, A)
    % 总未知数 2(N+1)
    n_unknown = 2*(N+1);
    n_eq      = 2*(N+1);  % 每个 p 在 tau+ 和 tau- 各一条式子

    M   = zeros(n_eq, n_unknown);
    rhs = zeros(n_eq, 1);

    % 两个边界的 tau 和符号
    tau_s  = [tau_p, tau_m];    % s=1: tau+, s=2: tau-
    sign_s = [1, -1];           % 对应式 (29) 右边的 ±

    for p = 0:N
        lambda_p = p + 0.5;

        for s = 1:2
            tau = tau_s(s);
            sgn = sign_s(s);

            % 行索引：每个 p 有两行：row_plus, row_minus
            row = 2*p + s;   % p=0 -> row=1,2; p=1 -> row=3,4; ...

            % --------- 先写右端项：论文 (29) 右边 ----------
            % RHS_p^s = ± a A sqrt(2) * exp( -(p+1/2) |tau_s| )
            rhs(row) = sgn * a * A * sqrt(2) * exp(-lambda_p * abs(tau));

            % --------- 左端：用式 (29) 展开 ----------
            % 式 (29)：
            %  cosh(tau) * c_p'(tau)
            % - (p/(2p-1))   * c_{p-1}'(tau)
            % - ((p+1)/(2p+3)) * c_{p+1}'(tau)
            % + (sinh(tau)/2)* c_p(tau)
            %
            % 再用通解 (27)：
            %  c_n(tau)  = a_n e^{λ_n(tau - tau+)} + b_n e^{-λ_n(tau - tau-)}
            %  c_n'(tau) = λ_n [ a_n e^{λ_n(tau - tau+)} - b_n e^{-λ_n(tau - tau-)} ]
            %
            % 这一行只会涉及 n = p-1, p, p+1 三个阶数
            % （注意 p=0 时没有 p-1，p=N 时没有 p+1）

            % 先处理 n = p
            n = p;
            lambda_n = n + 0.5;
            % c_n 和 c_n' 对 a_n, b_n 的系数
            c_da  = exp(lambda_n * (tau - tau_p));       % ∂c_n/∂a_n
            c_db  = exp(-lambda_n * (tau - tau_m));      % ∂c_n/∂b_n
            dc_da = lambda_n * c_da;                     % ∂c_n'/∂a_n
            dc_db = -lambda_n * c_db;                    % ∂c_n'/∂b_n

            % 该 n 在式 (29) 中的系数
            coef_d = cosh(tau);        % 乘在 c_p' 上
            coef_c = sinh(tau) / 2;    % 乘在 c_p 上

            % 映射到矩阵列索引
            col_a = n + 1;         % a_n
            col_b = (N+1) + n + 1; % b_n

            M(row, col_a) = M(row, col_a) + coef_d * dc_da + coef_c * c_da;
            M(row, col_b) = M(row, col_b) + coef_d * dc_db + coef_c * c_db;

            % 处理 n = p-1
            if p >= 1
                n = p - 1;
                lambda_n = n + 0.5;

                c_da  = exp(lambda_n * (tau - tau_p));
                c_db  = exp(-lambda_n * (tau - tau_m));
                dc_da = lambda_n * c_da;
                dc_db = -lambda_n * c_db;

                coef_d = -p / (2*p - 1);   % 乘在 c_{p-1}' 上
                coef_c = 0;               % 没有 c_{p-1} 项

                col_a = n + 1;
                col_b = (N+1) + n + 1;

                M(row, col_a) = M(row, col_a) + coef_d * dc_da + coef_c * c_da;
                M(row, col_b) = M(row, col_b) + coef_d * dc_db + coef_c * c_db;
            end

            % 处理 n = p+1
            if p <= N-1
                n = p + 1;
                lambda_n = n + 0.5;

                c_da  = exp(lambda_n * (tau - tau_p));
                c_db  = exp(-lambda_n * (tau - tau_m));
                dc_da = lambda_n * c_da;
                dc_db = -lambda_n * c_db;

                coef_d = -(p+1) / (2*p + 3);  % 乘在 c_{p+1}' 上
                coef_c = 0;                  % 没有 c_{p+1} 项

                col_a = n + 1;
                col_b = (N+1) + n + 1;

                M(row, col_a) = M(row, col_a) + coef_d * dc_da + coef_c * c_da;
                M(row, col_b) = M(row, col_b) + coef_d * dc_db + coef_c * c_db;
            end
        end
    end
end

% =====================================================================
%  在 (tau, mu) 网格上重构 c(tau, mu)
% =====================================================================
function C = reconstruct_c(TAU, MU, a, tau_p, tau_m, a_n, b_n, N)
    % TAU, MU: 网格矩阵
    % a_n, b_n: 系数向量 (长度 N+1)

    [n_mu, n_tau] = size(TAU);
    C = zeros(n_mu, n_tau);

    % 由于 MU 每列都相同，先提取 mu_vec 并预计算 Legendre 多项式
    mu_vec = MU(:, 1);
    L_mu = zeros(n_mu, N+1);
    for n = 0:N
        % legendre(n, mu_vec) 返回 (n+1) × n_mu，第一行是 m=0 的 P_n
        P = legendre(n, mu_vec);
        L_mu(:, n+1) = P(1, :).';
    end

    tau_vec = TAU(1, :);  % 每行 tau 相同

    % 对每个 tau 点，先算 cn(tau)，再一次性做矩阵乘
    for j = 1:n_tau
        tau = tau_vec(j);

        cn = zeros(N+1, 1);
        for n = 0:N
            lambda_n = n + 0.5;
            cn(n+1) = a_n(n+1) * exp(lambda_n*(tau - tau_p)) + ...
                      b_n(n+1) * exp(-lambda_n*(tau - tau_m));
        end

        C(:, j) = sqrt(cosh(tau) - mu_vec) .* (L_mu * cn);
    end
end

% =====================================================================
%  双球坐标 -> 柱坐标 (rho, z)
% =====================================================================
function [RHO, Z] = bispherical_to_cyl(TAU, MU, a)
    % 论文标准公式 (只用 rho,z)：
    %  rho = a * sqrt(1 - mu^2) / (cosh(tau) - mu)
    %  z   = a * sinh(tau)      / (cosh(tau) - mu)

    denom = cosh(TAU) - MU;
    RHO   = a * sqrt(1 - MU.^2) ./ denom;
    Z     = a * sinh(TAU)       ./ denom;
end
