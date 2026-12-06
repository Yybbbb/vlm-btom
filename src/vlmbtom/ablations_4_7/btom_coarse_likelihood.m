function btom_coarse_likelihood(btom_dir, out_file, beta_score, reward_levels, belief_points)
% btom_coarse_likelihood(btom_dir, out_file, beta_score, reward_levels, belief_points)
%
% The original BToM planner's likelihood of every scenario's path (Baker et al. 2017, experiment 1) for a coarsened
% state space, computed with the authors' own code (btom_dir = BToM/BeliefDesireInference; nothing in it is written):
% the MOMDP of each world set is built and solved as in btom_solve_momdps.m, and each path is scored as in
% btom_score_scenarios.m, but for the reward vectors whose three levels (Korean, Lebanese, Mexican; 1-7 on the
% authors' 7-level grid) are all in reward_levels, and for one initial belief at a time: the columns of
% belief_points (over the worlds Lebanese, Mexican, nothing in the spot marked "?"), smoothed as the authors smooth
% their belief grid (b_sub_space). With a single initial belief, logsumexp of the last forward message is
% log P(path | reward, initial belief) in the true world.
%
% Writes out_file (JSON): beta, reward_levels, rewards (one row of levels per reward vector), belief_points,
% beliefs (after smoothing), and per scenario its number, world set, true world, the belief after the first
% observation for each initial belief, and log_likelihood(reward, belief).

cd(btom_dir);
addpath([btom_dir '/code']);
addpath([btom_dir '/code/model']);
load('data/stimuli.mat');
btom_parameters;
load('code/visilibity/observation_distribution.mat');

n_world = size(belief_points, 1);
n_b0 = size(belief_points, 2);
b_sub0 = belief_points * (1 - b_sub_space) + b_sub_space / n_world;

n_levels = numel(reward_levels);
combos = double(ind2subv(repmat(n_levels, 1, 3), 1:(n_levels ^ 3)));
levels = reward_levels(combos);
n_combo = size(levels, 1);

n_scenario = length(scenario);
loglik = nan(n_scenario, n_combo, n_b0);
belief1 = nan(n_scenario, n_b0, n_world);

for nw = 1:length(worlds)
  goal_reward = create_goal_reward(worlds{nw}, n_reward_grid);
  G = double(ind2subv(repmat(n_reward_grid, 1, size(goal_reward, 2)), 1:size(goal_reward, 1)));
  [c_trans, c_sub, is_c_ind_valid] = create_coord_trans(worlds{nw}, action, move_noise);
  w_trans = eye(length(worlds{nw}));
  [s_sub, s_dim, b_sub, b_sub_to_g_sub, g_ind_to_b_ind] = create_belief_state(is_c_ind_valid, n_belief_grid);
  [s_trans, s_trans_ind] = create_belief_state_sptrans(s_dim, s_sub, w_trans, c_trans, obs_dist{nw}, b_sub, ...
                                                       b_sub_to_g_sub, g_ind_to_b_ind);
  mdp_options.trans_ind = s_trans_ind;
  in_set = find(cellfun(@(s) s.condition(1) == nw, scenario));
  for k = 1:n_combo
    ng = find(all(G == levels(k, :), 2));
    s_reward = create_belief_state_reward(worlds{nw}, s_sub, s_dim, b_sub, c_sub, is_c_ind_valid, ...
                                          goal_reward(ng, :), action_cost);
    [Q, V] = mdp_Q_VI([], s_trans, s_reward, mdp_options);
    for ns = in_set
      wi = scenario{ns}.condition(2);
      for bi = 1:n_b0
        [b_unique, b_ind, fwd] = score_momdp_path(scenario{ns}.path, wi, b_sub0(:, bi), 0, Q, V, beta_score, ...
                                   s_dim, w_trans, c_trans, obs_dist{nw}, b_sub_to_g_sub, g_ind_to_b_ind, b_precision);
        if size(b_unique{1}, 2) ~= 1
          error('scenario %d: the first observation splits the initial belief', ns);
        end
        loglik(ns, k, bi) = logsumexp(fwd{end}(:), 1);
        belief1(ns, bi, :) = b_unique{1};
      end
    end
  end
  printf('world set %d done\n', nw); fflush(stdout);
end

result.beta = beta_score;
result.reward_levels = reward_levels;
result.rewards = levels;
result.belief_points = belief_points';
result.beliefs = b_sub0';
result.scenarios = cell(1, n_scenario);
for ns = 1:n_scenario
  s.scenario = ns;
  s.world_set = scenario{ns}.condition(1);
  s.true_world = scenario{ns}.condition(2);
  s.belief_after_first_observation = squeeze(belief1(ns, :, :));
  s.log_likelihood = squeeze(loglik(ns, :, :));
  result.scenarios{ns} = s;
end
fid = fopen(out_file, 'w');
fputs(fid, jsonencode(result));
fclose(fid);
end
