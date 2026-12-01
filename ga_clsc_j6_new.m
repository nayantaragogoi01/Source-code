clc
clear all
close all
%rng(160);
%%%%%%%%%%%%%%%% Input Data %%%%%%%%%%%%%%%%%%%%%%%%
% Decision variables: q, q_d, m
%
% This is an UNCONSTRAINED problem: m', m1, m2, m3 are computed
% deterministically from q, q_d, m via ceiling formulas (so there is no
% equality constraint to enforce), and q, q_d, m only need to lie inside
% their box bounds (lmt below) -- which the binary GA encoding already
% guarantees by construction. So there is nothing left to check: fitness
% is simply the cost function value, no feasibility test, no penalty,
% no constraint-violation bookkeeping.

% Define the number of real variables
nv = 3;  % Total no of decision variables: [q, q_d, m]

% Lower and upper bounds for all variables
lmt = [0.1, 1000;     % q
       0.1, 135;     % q_d
       1, 1000];      % m

% Accuracy of real variables (number of digits after decimal place)
d1 = [4, 4, 0];  % q, q_d continuous with 4 decimals; m is integer

pop = 200;        % Population size
maxgen = 1000;    % Maximum number of generations
pc = 0.8;         % Crossover probability
pm = 0.05;        % Mutation probability

%%%%%%%%%%%%%%%% System Parameters %%%%%%%%%%%%%%%%%%%%%%%%
% Retailer parameters
C_product = 5;        % Product cost per unit
h_product = 0.05;     % Holding cost for products
O_product = 1000;       % Order cost for products

% Manufacturer parameters
C_A =5;            % Reassembly cost per unit
O_Man = 500;          % Order cost for manufacturer
A_Man = 350;          % Setup cost for manufacturer
H_Man = 0.02;        % Holding cost for manufacturer
C_Man = 35;         % Purchasing cost per unit
H_product = 0.06;     % Holding cost parameter for manufacturer

% M1 - Remanufacturing parameters
C_Reu = 5;           % Remanufacturing cost
A_Reu = 300;         % Setup cost for M1
O_Reu = 400;         % Order cost for M1
H_Reu = [0.01; 0.03; 0.01; 0.02; 0.03; 0.01];  % Holding cost for reusing
S_reu=6;   % Selling price of reusable components

% M2 - Refurbishing parameters
C_Rem = 5;           % Refurbishing cost
c_rem = 7;          % Refurbishing cost per unit
A_Rem = 300;         % Setup cost for M2
O_Rem = 200;          % Order cost for M2
H_Rem = [0.02; 0.01; 0.04; 0.03; 0.01; 0.02];  % Holding cost for remamufacturing
S_rem=6;  %Selling price of remanufacturable components

% Collection center parameters
C_R = 30;            % Return product cost per unit
D_R = 20;             % Disassembly cost per unit
C_Q = 10;           % Quality inspection cost per cycle
H_R = 0.05;           % Holding cost for returns
C_Disp = 5;          % Disposal cost per unit

% System parameters
d = 50000;           % Demand rate per year
d_A = 170000;        % Disassembly rate per year
r_A = 60000;         % Reassembly rate for remanufactured components
r_A_prime = 60000;   % Reassembly rate for refurbished components
a_A = 70000;         % Reassembly rate for new components
n = 6;               % Number of components

% Random variables (expected values)
E1 = 0.75;           % E(alpha)
E2 = [0.2; 0.2; 0.21; 0.25; 0.15; 0.12];  % E(sigma_r^j)
E3 = [0.3; 0.3; 0.25; 0.32; 0.35; 0.4];  % E(sigma_s^j)
E4 = 0.12;            % E(sigma_r^k) - minimum of E(sigma_r^j)
E5 = 0.25;            % E(sigma_s^l) - minimum of E(sigma_s^j)

% Component-specific costs for collection center (C_j^Reu and C_j^Rem)
C_j_Reu = [0.6; 0.2; 0.5; 0.4; 0.22; 0.35];  % C_j^Reu for j=1 to 6
C_j_Rem = [0.05; 0.16; 0.9; 0.7; 0.45; 0.65];  % C_j^Rem for j=1 to 6

%Scenario 1
%E2 = [0.18; 0.18; 0.189; 0.225; 0.135; 0.108];  % E(sigma_r^j)
%E3 = [0.27; 0.27; 0.225; 0.288; 0.315; 0.36];  % E(sigma_s^j)
%E4 = 0.108;            % E(sigma_r^k) - minimum of E(sigma_r^j)
%E5 = 0.225;            % E(sigma_s^l) - minimum of E(sigma_s^j)

%Scenario 2
%E2 = [0.18; 0.18; 0.189; 0.225; 0.135; 0.108];  % E(sigma_r^j)
%E3 = [0.33; 0.33; 0.275; 0.352; 0.385; 0.44];  % E(sigma_s^j)
%E4 = 0.108; 
%E5 = 0.275;

%Scenario 4
%E2 = [0.22; 0.22; 0.231; 0.275; 0.165; 0.132];
%E3 = [0.27; 0.27; 0.225; 0.288; 0.315; 0.36];
%E4=0.132;
%E5=0.225;

%Scenario 5
%E2 = [0.22; 0.22; 0.231; 0.275; 0.165; 0.132];
%E3 = [0.33; 0.33; 0.275; 0.352; 0.385; 0.44];
%E4=0.132;
%E5=0.275;

tic;
%%%%%%%%%%%%%%%% Binary Individual Form %%%%%%%%%%%%%%%%
slen = zeros(nv, 1);
tlen = 0;
for j = 1:nv
    ltmp = log((lmt(j,2) - lmt(j,1)) * 10^d1(j) + 1) / log(2);
    slen(j,1) = ceil(ltmp);
    tlen = tlen + slen(j,1);
end

%%%%%%%%%%%%%%%% Binary Individual Initialize %%%%%%%%%%%%%%%%
bp = zeros(pop, tlen);
for p = 1:pop
    for s = 1:tlen
        if rand <= 0.5
            bp(p,s) = 0;
        else
            bp(p,s) = 1;
        end
    end
end

%%%%%%%%%%%%%%%% Binary Individual Decode %%%%%%%%%%%%%%%%
xp = zeros(pop, nv);
for p = 1:pop
    c = 0;
    for j = 1:nv
        sum_bits = 0;
        for k = 1:slen(j,1)
            sum_bits = sum_bits + bp(p, c+k) * (2^(slen(j,1)-k));
        end
        xp(p,j) = lmt(j,1) + sum_bits * ((lmt(j,2) - lmt(j,1)) / (2^slen(j,1) - 1));
        % Round the integer variable (m, the 3rd variable)
        if j == 3
            xp(p,j) = round(xp(p,j));
        end
        c = c + slen(j,1);
    end
end

%%%%%%%%%%%%%%%% Function Evaluation %%%%%%%%%%%%%%%%
fp = zeros(pop, 1);
for p = 1:pop
    q = xp(p,1);
    q_d = xp(p,2);
    m = xp(p,3);

    fp(p,1) = calculate_total_cost(q, q_d, m, ...
        d, d_A, r_A, r_A_prime, a_A, n, ...
        E1, E2, E3, E4, E5, ...
        C_product, h_product, O_product, ...
        C_A, O_Man, A_Man, H_Man, C_Man, H_product, ...
        C_Reu, A_Reu, O_Reu, H_Reu, ...
        C_Rem, c_rem, A_Rem, O_Rem, H_Rem,S_reu, ...
        C_R, D_R, C_Q, H_R, C_Disp, C_j_Reu, C_j_Rem, S_rem);
end

%%%%%%%%%%%%%%%% Main GA Loop (unconstrained) %%%%%%%%%%%%%%%%
Fval = zeros(maxgen, 1);
Iter = zeros(maxgen, 1);

for gen = 1:maxgen

    %%% GA Tournament Selection %%%
    id = zeros(pop, 1);
    for p = 1:pop
        q_sel = p;
        while q_sel == p
            r = rand;
            q_sel = floor(r * pop);
            if q_sel == 0
                q_sel = 1;
                break
            end
        end
        if fp(p,1) < fp(q_sel,1)
            id(p,1) = p;
        else
            id(p,1) = q_sel;
        end
    end

    %%% GA Two-point Crossover %%%
    bc = zeros(pop, tlen);
    k = 0;
    while k < pop
        p_cross = 1;
        q_cross = 1;
        while (p_cross == q_cross)
            r = rand;
            p_cross = floor(r * pop);
            if p_cross == 0
                p_cross = 1;
            end
            r = rand;
            q_cross = floor(r * pop);
            if q_cross == 0
                q_cross = 1;
            end
        end
        p_cross = id(p_cross, 1);
        q_cross = id(q_cross, 1);

        r = rand;
        if r <= pc
            cs1 = 1;
            cs2 = 1;
            while cs1 == cs2
                r = rand;
                cs1 = floor(r * (tlen - 1));
                if cs1 == 0
                    cs1 = 1;
                end
                r = rand;
                cs2 = floor(r * (tlen - 1));
                if cs2 == 0
                    cs2 = 1;
                end
                if cs1 > cs2
                    tmp = cs1;
                    cs1 = cs2;
                    cs2 = tmp;
                end
            end

            for s = 1:cs1
                bc(k+1, s) = bp(p_cross, s);
                bc(k+2, s) = bp(q_cross, s);
            end
            for s = cs1+1:cs2
                bc(k+1, s) = bp(q_cross, s);
                bc(k+2, s) = bp(p_cross, s);
            end
            for s = cs2+1:tlen
                bc(k+1, s) = bp(p_cross, s);
                bc(k+2, s) = bp(q_cross, s);
            end
        else
            for s = 1:tlen
                bc(k+1, s) = bp(p_cross, s);
                bc(k+2, s) = bp(q_cross, s);
            end
        end
        k = k + 2;
    end

    %%% GA Binary Mutation %%%
    for p = 1:pop
        for s = 1:tlen
            r = rand;
            if r <= pm
                if bc(p, s) == 0
                    bc(p, s) = 1;
                else
                    bc(p, s) = 0;
                end
            end
        end
    end

    %%% Binary Individual Decode for Children %%%
    xc = zeros(pop, nv);
    for p = 1:pop
        c = 0;
        for j = 1:nv
            sum_bits = 0;
            for k = 1:slen(j,1)
                sum_bits = sum_bits + bc(p, c+k) * (2^(slen(j,1)-k));
            end
            xc(p,j) = lmt(j,1) + sum_bits * ((lmt(j,2) - lmt(j,1)) / (2^slen(j,1) - 1));
            if j == 3
                xc(p,j) = round(xc(p,j));
            end
            c = c + slen(j,1);
        end
    end

    %%% Function Evaluation at Children %%%
    fc = zeros(pop, 1);
    for p = 1:pop
        q = xc(p,1);
        q_d = xc(p,2);
        m = xc(p,3);

        fc(p,1) = calculate_total_cost(q, q_d, m, ...
            d, d_A, r_A, r_A_prime, a_A, n, ...
            E1, E2, E3, E4, E5, ...
            C_product, h_product, O_product, ...
            C_A, O_Man, A_Man, H_Man, C_Man, H_product, ...
            C_Reu, A_Reu, O_Reu, H_Reu, ...
            C_Rem, c_rem, A_Rem, O_Rem, H_Rem, S_reu,...
            C_R, D_R, C_Q, H_R, C_Disp, C_j_Reu, C_j_Rem, S_rem);
    end

    %%% Elite Preservation (combine parents + children, keep best pop) %%%
    b = zeros(2*pop, tlen);
    x = zeros(2*pop, nv);
    f = zeros(2*pop, 1);

    for i = 1:pop
        for s = 1:tlen
            b(i, s) = bp(i, s);
        end
        for j = 1:nv
            x(i, j) = xp(i, j);
        end
        f(i, 1) = fp(i, 1);

        for s = 1:tlen
            b(pop+i, s) = bc(i, s);
        end
        for j = 1:nv
            x(pop+i, j) = xc(i, j);
        end
        f(pop+i, 1) = fc(i, 1);
    end

    %%% Sort Combined Population directly by cost (no constraints) %%%
    for p = 1:2*pop-1
        for q_idx = p+1:2*pop
            if f(p,1) > f(q_idx,1)
                tmp_f = f(p,1);
                f(p,1) = f(q_idx,1);
                f(q_idx,1) = tmp_f;

                for s = 1:tlen
                    tmp_b = b(p,s);
                    b(p,s) = b(q_idx,s);
                    b(q_idx,s) = tmp_b;
                end

                for j = 1:nv
                    tmp_x = x(p,j);
                    x(p,j) = x(q_idx,j);
                    x(q_idx,j) = tmp_x;
                end
            end
        end
    end

    %%% Form Next Population %%%
    for i = 1:pop
        for s = 1:tlen
            bp(i, s) = b(i, s);
        end
        for j = 1:nv
            xp(i, j) = x(i, j);
        end
        fp(i, 1) = f(i, 1);
    end

    Fval(gen,1) = fp(1,1);
    Iter(gen,1) = gen;

    if mod(gen, 50) == 0
        [~, m_prime, m1, m2, m3] = calculate_total_cost(xp(1,1), xp(1,2), xp(1,3), ...
            d, d_A, r_A, r_A_prime, a_A, n, ...
            E1, E2, E3, E4, E5, ...
            C_product, h_product, O_product, ...
            C_A, O_Man, A_Man, H_Man, C_Man, H_product, ...
            C_Reu, A_Reu, O_Reu, H_Reu, ...
            C_Rem, c_rem, A_Rem, O_Rem, H_Rem, S_reu, ...
            C_R, D_R, C_Q, H_R, C_Disp, C_j_Reu, C_j_Rem, S_rem);
        fprintf('Generation %d: Best Cost = %.6f\n', gen, fp(1,1));
        fprintf('Best Solution: q=%.4f, q_d=%.4f, m=%.0f  [derived: m''=%.0f, m1=%.0f, m2=%.0f, m3=%.0f]\n', ...
            xp(1,1), xp(1,2), xp(1,3), m_prime, m1, m2, m3);
    end
end

%%% Plot Results %%%
figure(1);
plot(Iter, Fval, 'b-', 'LineWidth', 1.0);
xlabel('Generation', 'FontSize', 12);
ylabel('Best Objective Value', 'FontSize', 12);
title('Convergence of Objective Function', 'FontSize', 14);
grid on;
set(gca, 'FontSize', 11);

%%% Display final results %%%
[best_cost, m_prime_final, m1_final, m2_final, m3_final] = calculate_total_cost( ...
    xp(1,1), xp(1,2), xp(1,3), ...
    d, d_A, r_A, r_A_prime, a_A, n, ...
    E1, E2, E3, E4, E5, ...
    C_product, h_product, O_product, ...
    C_A, O_Man, A_Man, H_Man, C_Man, H_product, ...
    C_Reu, A_Reu, O_Reu, H_Reu, ...
    C_Rem, c_rem, A_Rem, O_Rem, H_Rem, S_reu, ...
    C_R, D_R, C_Q, H_R, C_Disp, C_j_Reu, C_j_Rem, S_rem);

fprintf('\n========== Final Results ==========\n');
fprintf('Best Objective Value : %.6f\n', best_cost);
fprintf('\nOptimal Decision Variables:\n');
fprintf('q   = %.4f\n', xp(1,1));
fprintf('q_d = %.4f\n', xp(1,2));
fprintf('m   = %.0f\n', xp(1,3));
fprintf('\nDerived Quantities (computed from q, q_d, m):\n');
fprintf('m'' = %.0f\n', m_prime_final);
fprintf('m1  = %.0f\n', m1_final);
fprintf('m2  = %.0f\n', m2_final);
fprintf('m3  = %.0f\n', m3_final);



fprintf('\nCycle Information:\n');
fprintf('-----------------------------------\n');

mq = xp(1,3) * xp(1,1);

T  = xp(1,1) / d;      % Since T = q/d
tc = xp(1,3) * T;      % tc = m*T

fprintf('mq (Production quantity per cycle)      = %.4f\n', mq);
fprintf('t_c = mq/d (Cycle time)                 = %.8f years\n', tc);
fprintf('t_c                                    = %.4f days\n', tc*365);
fprintf('T = q/d         = %.8f years\n', T);
fprintf('T               = %.4f days\n', T*365);
fprintf('\nReverse Flow Quantities:\n');
fprintf('-----------------------------------\n');
fprintf('E(alpha)mq (Returned products)          = %.4f\n', E1*mq);
fprintf('Reuse quantity                          = %.4f\n', E4*E1*mq);
fprintf('Refurbish quantity                      = %.4f\n', E5*E1*mq);
fprintf('New component quantity                  = %.4f\n', ...
    mq - E4*E1*mq - E5*E1*mq);

CPU_Time = toc;
fprintf('\nCPU Running Time = %.4f seconds\n', CPU_Time);



fprintf('\n========== Disposable Components Calculation ==========\n');
% Calculate disposable components for display
disposable_component = (1 - E2 - E3) * E1 * xp(1,1) * xp(1,3);
total_disposable = sum(disposable_component);
fprintf('\n  Total Disposable Components = %.4f\n', total_disposable);
fprintf('  Total Disposal Cost = %.4f\n', C_Disp * total_disposable);







%%%%%%%%%%%%%%%%%%%%%% Helper Function %%%%%%%%%%%%%%%%%%%%%%

function [cost, m_prime, m1, m2, m3] = calculate_total_cost(q, q_d, m, ...
    d, d_A, r_A, r_A_prime, a_A, n, ...
    E1, E2, E3, E4, E5, ...
    C_product, h_product, O_product, ...
    C_A, O_Man, A_Man, H_Man, C_Man, H_product, ...
    C_Reu, A_Reu, O_Reu, H_Reu, ...
    C_Rem, c_rem, A_Rem, O_Rem, H_Rem, S_reu, ...
    C_R, D_R, C_Q, H_R, C_Disp, C_j_Reu, C_j_Rem, S_rem)

    % ---- Derived quantities (functions of q, q_d, m only) ----
    if q_d > 0
        m_prime = floor(E1 * m * q / q_d);
    else
        m_prime = 0;
    end
    if q > 0
        m1 = floor(E4 * E1 * m * q / q);
        m2 = floor(E5 * E1 * m * q / q);
        numerator = m*q - (E4 + E5) * E1 * m * q;
        if numerator >= 0
            m3 = floor(numerator / q);
        else
            m3 = 0;
        end
    else
        m1 = 0; m2 = 0; m3 = 0;
    end

    % Calculate pi1 - Collection Center Cost
    term1_collection = C_R * E1 * m * q + C_Q * n * E1 * m * q + D_R * E1 * m * q;

    term2_collection = H_R * (0.5 * m * (q/d) * E1 * d * ((m*q/d) - (E1*m*q/d_A)) + ...
        m * (q/d) * ((E1 * d * q_d)/d_A) + ...
        m * (q/d) * (E1*m*q - E1*d*((m*q/d) - (E1*m*q/d_A)) - E1*d*(q_d/d_A)) - ...
        m_prime * ((E1 * d * q_d^2)/(2 * d_A)));

    term3_collection = 0;
    for j = 1:n
        term3_collection = term3_collection + C_j_Reu(j) * (0.5 * (E1*m*q/d_A) * E2(j) * d_A * (E1*m*q/d_A)) + ...
            C_j_Rem(j) * (0.5 * (E1*m*q/d_A) * E3(j) * d_A * (E1*m*q/d_A));
    end

    term4_collection = C_Disp * sum(E1*m*q - (E2 + E3) * E1 * m * q);

    pi1 = term1_collection + term2_collection + term3_collection + term4_collection;

    % Calculate pi2 - Manufacturer Cost
    % M1 - Reusing Cost
    pi_M1 = C_Reu * sum(E2 * d_A * (E1*m*q/d_A)) + ...
        C_A * (E4 * d_A * (E1*m*q/d_A)) + A_Reu + O_Reu;
    term_M1_holding = 0;
    for j = 1:n
   %     term_M1_holding = term_M1_holding + H_Rem(j) * (n * 0.5 * m1 * (q/d) * E4 * d_A * (E1*m*q/d_A) + ...
        %    m*q * (E2(j) * d_A * (E1*m*q/d_A)) - E4 * d_A * (E1*m*q/d_A));
     term_M1_holding = term_M1_holding + H_Reu(j)* (m1* (q/d)* (n* 0.5 * E4* E1*m*q + (E2(j)*E1*m*q - E4* E1*m*q)))-...
         S_reu*(E2(j)* E1* m* q- E4* E1*m*q) ;
    end
    pi_M1 = pi_M1 + term_M1_holding;

    % M2 - Remanufacturing Cost
    pi_M2 = C_Rem * sum(E3 * d_A * (E1*m*q/d_A)) + O_Rem + ...
        (C_A + c_rem) * (E5 * d_A * (E1*m*q/d_A)) + A_Rem;
    term_M2_holding = 0;
    for j = 1:n
      % term_M2_holding = term_M2_holding + H_Ref(j) * (n * 0.5 * m2 * (q/d) * E5 * d_A * (E1*m*q/d_A) + ...
       %     m*q * (E3(j) * d_A * (E1*m*q/d_A)) - E5 * d_A * (E1*m*q/d_A));
     term_M2_holding = term_M2_holding + H_Rem(j)* (m2* (q/d)* (n*0.5*E5* E1* m*q + (E3(j)*E1*m*q -E5*E1*m*q))) - ...
         S_rem * (E3(j)* E1 *m*q - E5* E1* m*q) ;
    end
    pi_M2 = pi_M2 + term_M2_holding;

    % M3 - New Manufacturing Cost
    pi_M3 = C_A * (m*q - (E4 * d_A * (E1*m*q/d_A) + E5 * d_A * (E1*m*q/d_A))) + ...
        O_Man + A_Man + ...
        H_Man * (n * 0.5 * m3 * (q/d) * (m*q - (E4 * d_A * (E1*m*q/d_A) + E5 * d_A * (E1*m*q/d_A)))) + ...
        C_Man * (n * (m*q - (E4 * d_A * (E1*m*q/d_A) + E5 * d_A * (E1*m*q/d_A))));

    % ---- FIXED: the whole bracketed expression (including the
    % trailing -mq^2/(2d) term) is multiplied by H_product, and the
    % (a_A - d) term must divide the FULL numerator by a_A (not by r_A) ----
    X_new = m*q - E4*E1*m*q - E5*E1*m*q;  % mq - E(sigma_r^k)E(alpha)mq - E(sigma_s^l)E(alpha)mq
    pi2_holding = H_product * ( ((m*q)/(2*d)) * ...
        (2*q + (r_A - d) * ((E4 * E1 * m * q)/r_A) + ...
        (r_A_prime - d) * ((E5 * E1 * m * q)/r_A_prime) + ...
        (a_A - d) * (X_new / a_A)) ...
        - (m*q^2)/(2*d) );

    pi2 = pi_M1 + pi_M2 + pi_M3 + pi2_holding;

    % Calculate pi3 - Retailer Cost
    pi3 = C_product * (m*q) + h_product * (m*q^2/(2*d)) + O_product;

    pi_total = pi1 + pi2 + pi3;

    if m*q > 0
        cost = (d/(m*q)) * pi_total;
    else
        cost = Inf;
    end
end