import os
import numpy as np
import torch
import torch.nn.functional as F
import setproctitle
import pandas as pd
from causal_module import CausalRepresentationModule
from scmcc.common.valuenorm import ValueNorm
from torch.distributions import Categorical
from scmcc.utils.trans_tools import _t2n
from scmcc.utils.envs_tools import (
    make_eval_env,
    make_train_env,
    make_render_env,
    set_seed,
    get_num_agents,
)
from scmcc.utils.models_tools import init_device
from scmcc.algorithms.scmcc import scmcc as Policy
from scmcc.algorithms.critics.soft_twin_continuous_q_critic import SoftTwinContinuousQCritic
from scmcc.common.buffers.off_policy_buffer_fp import OffPolicyBufferFP
from scmcc.utils.configs_tools import init_dir, save_config, get_task_name

import torch
import numpy as np

def _to_tensor(self, x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device=self.device)

def concat_joint_actions(self, actions):
    """
    actions: list of [B, act_dim_i]
    return: [B, sum(act_dim_i)]
    """
    return torch.cat(actions, dim=-1)

def infer_causal_reward(self, share_obs, actions):
    """
    share_obs: [B, obs_dim]
    actions: list of [B, act_dim_i]
    return: mu, logvar, c, r_hat
    """
    joint_actions = self.concat_joint_actions(actions)
    return self.causal_module(share_obs, joint_actions)


num=2
beta = 0.1

class Runner:
    def __init__(self, args, algo_args, env_args):
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args

        self.task_name = get_task_name(args["env"], env_args)
        self.state_type = env_args.get("state_type", "EP")
        self.share_param = algo_args["algo"]["share_param"]
        self.fixed_order = algo_args["algo"]["fixed_order"]

        set_seed(algo_args["seed"])
        self.device = init_device(algo_args["device"])

        if (
            "use_valuenorm" in self.algo_args["train"]
            and self.algo_args["train"]["use_valuenorm"]
        ):
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

        self.envs = make_train_env(
            args["env"],
            algo_args["seed"]["seed"],
            algo_args["train"]["n_rollout_threads"],
            env_args,
        )

        self.eval_envs = (
            make_eval_env(
                args["env"],
                algo_args["seed"]["seed"],
                algo_args["eval"]["n_eval_rollout_threads"],
                env_args,
            )
            if algo_args["eval"]["use_eval"]
            else None
        )

        self.num_agents = get_num_agents(args["env"], env_args, self.envs)
        self.agent_deaths = np.zeros(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1)
        )

        self.action_spaces = self.envs.action_space
        for agent_id in range(self.num_agents):
            self.action_spaces[agent_id].seed(algo_args["seed"]["seed"] + agent_id + 1)

        # actors
        self.actor = []
        for agent_id in range(self.num_agents):
            agent = Policy(
                {**algo_args["model"], **algo_args["algo"]},
                self.envs.observation_space[agent_id],
                self.envs.action_space[agent_id],
                device=self.device,
            )
            self.actor.append(agent)

        # critic
        self.critic = SoftTwinContinuousQCritic(
            {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
            self.envs.share_observation_space[0],
            self.envs.action_space,
            self.num_agents,
            self.state_type,
            device=self.device,
        )

        # replay buffer
        self.buffer = OffPolicyBufferFP(
            {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
            self.envs.share_observation_space[0],
            self.num_agents,
            self.envs.observation_space,
            self.envs.action_space,
        )

        # ========= causal module =========
        share_obs_dim = self.envs.share_observation_space[0].shape[0]
        joint_act_dim = int(sum(np.prod(a.shape) for a in self.envs.action_space))

        self.causal_module = CausalRepresentationModule(
            obs_dim=share_obs_dim,
            act_dim=joint_act_dim,
            latent_dim=algo_args["model"].get("causal_latent_dim", 32),
            hidden_dim=algo_args["model"].get("causal_hidden_dim", 128),
        ).to(self.device)

        self.causal_optimizer = torch.optim.Adam(
            self.causal_module.parameters(),
            lr=algo_args["model"].get("causal_lr", 3e-4),
        )

        self.causal_beta = algo_args["model"].get("causal_beta", 1e-3)
        self.policy_freq = algo_args["algo"].get("policy_freq", 1)
        self.cf_samples = algo_args["algo"].get("cf_samples", 4)

        self.total_it = 0

        # ========= SAC temperature =========
        if self.algo_args["algo"].get("auto_alpha", False):
            self.target_entropy = []
            self.log_alpha = []
            self.alpha_optimizer = []
            self.alpha = []

            for agent_id in range(self.num_agents):
                target_ent = -0.98 * np.log(
                    1.0 / np.prod(self.envs.action_space[agent_id].shape)
                )
                self.target_entropy.append(target_ent)

                log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
                self.log_alpha.append(log_alpha)

                self.alpha_optimizer.append(
                    torch.optim.Adam([log_alpha], lr=self.algo_args["algo"]["alpha_lr"])
                )
                self.alpha.append(torch.exp(log_alpha.detach()))
        else:
            self.alpha = [self.algo_args["algo"].get("alpha", 0.2)] * self.num_agents

        # ========= log / save =========
        self.run_dir, self.log_dir, self.save_dir, self.writter = init_dir(
            args["env"],
            env_args,
            args["algo"],
            args["exp_name"],
            algo_args["seed"]["seed"],
            logger_path=algo_args["logger"]["log_dir"],
        )
        save_config(args, algo_args, env_args, self.run_dir)

        self.log_file = open(
            os.path.join(self.run_dir, "progress.txt"), "w", encoding="utf-8"
        )

        setproctitle.setproctitle(
            f"{args['algo']}-{args['env']}-{args['exp_name']}"
        )

    def update_actor_with_counterfactual_advantage(self, sp_share_obs, sp_obs, sp_available_actions):
        share_obs_t = self._to_tensor(sp_share_obs)
        obs_t = [self._to_tensor(sp_obs[i]) for i in range(self.num_agents)]

        # sample current actions
        actions = []
        logp_actions = []
        for agent_id in range(self.num_agents):
            action, logp_action = self.actor[agent_id].get_actions_with_logprobs(
                sp_obs[agent_id],
                sp_available_actions[agent_id],
            )
            actions.append(action)
            logp_actions.append(logp_action)

        joint_actions = self.concat_joint_actions(actions)

        # Q(s,a)
        actions_tiled = torch.tile(joint_actions, (self.num_agents, 1))
        q_exec = self.critic.get_values(sp_share_obs, actions_tiled)
        # shape usually [n_agents, B, 1] or similar depending on your critic
        # below we assume [n_agents, B, 1]

        for agent_id in range(self.num_agents):
            self.actor[agent_id].turn_on_grad()

            # re-sample agent i action for policy gradient
            actions_i = actions.copy()
            logp_i_list = logp_actions.copy()

            actions_i[agent_id], logp_i_list[agent_id] = self.actor[agent_id].get_actions_with_logprobs(
                sp_obs[agent_id],
                sp_available_actions[agent_id],
            )

            # executed joint action Q
            joint_exec = self.concat_joint_actions(actions_i)
            joint_exec_tiled = torch.tile(joint_exec, (self.num_agents, 1))
            q_actual = self.critic.get_values(sp_share_obs, joint_exec_tiled)

            # ---------------------------------------------
            # counterfactual baseline:
            # E_{a_i' ~ pi_i}[ Q(s, (a_i', a_-i)) ]
            # ---------------------------------------------
            q_cf_list = []
            for _ in range(self.cf_samples):
                cf_actions = actions_i.copy()
                cf_action_i, _ = self.actor[agent_id].get_actions_with_logprobs(
                    sp_obs[agent_id],
                    sp_available_actions[agent_id],
                )
                cf_actions[agent_id] = cf_action_i
                joint_cf = self.concat_joint_actions(cf_actions)
                joint_cf_tiled = torch.tile(joint_cf, (self.num_agents, 1))
                q_cf = self.critic.get_values(sp_share_obs, joint_cf_tiled)
                q_cf_list.append(q_cf)

            q_cf_mean = torch.stack(q_cf_list, dim=0).mean(dim=0)

            # causal counterfactual advantage
            advantage_i = (q_actual - q_cf_mean).detach()

            # SAC-style entropy regularization
            logp_i = logp_i_list[agent_id]
            logp_i = torch.tile(logp_i, (self.num_agents, 1))

            actor_loss = torch.mean(self.alpha[agent_id] * logp_i - advantage_i)

            self.actor[agent_id].actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor[agent_id].actor_optimizer.step()
            self.actor[agent_id].turn_off_grad()

            # auto temperature
            if self.algo_args["algo"]["auto_alpha"]:
                alpha_loss = -(self.log_alpha[agent_id] * (logp_i_list[agent_id].detach() + self.target_entropy[agent_id])).mean()
                self.alpha_optimizer[agent_id].zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer[agent_id].step()
                self.alpha[agent_id] = torch.exp(self.log_alpha[agent_id].detach())

    def expand_action(self, actions, sp_available_actions, agent_id):
        random_actions_tensor = torch.zeros(self.num_random, len(actions), actions[0].shape[0], sp_available_actions.shape[-1]).to(self.device)
        sp_index = torch.FloatTensor(sp_available_actions).to(self.device)
        for i in range(self.num_random):
            for j in range(self.num_agents):
                if j == agent_id:
                    random_actions_tensor[i, j] = actions[j]
                else:
                    random_actions_tensor[i, j] = F.one_hot(torch.multinomial(sp_index[j], 1), sp_available_actions.shape[-1]).squeeze(-2)

        random_actions_tensors = []
        for i in range(random_actions_tensor.shape[1]):
            random_actions_tensors.append(torch.cat([actions[i].unsqueeze(0), random_actions_tensor[:, i]], 0))
        random_actions_tensors_ = torch.cat(random_actions_tensors, -1)

        random_actions_tensors_t = random_actions_tensors_.repeat(1, self.num_agents, 1) #torch.tile(random_actions_tensors_, (1, self.num_agents, 1))

        return random_actions_tensors_t

    def train(self):
        self.total_it += 1
        data = self.buffer.sample()

        (
            sp_share_obs,
            sp_obs,
            sp_actions,
            sp_available_actions,
            sp_reward,
            sp_done,
            sp_valid_transition,
            sp_term,
            sp_next_share_obs,
            sp_next_obs,
            sp_next_available_actions,
            sp_gamma,
        ) = data

        # ---- tensorize ----
        share_obs_t = self._to_tensor(sp_share_obs)
        reward_t = self._to_tensor(sp_reward)
        done_t = self._to_tensor(sp_done)
        gamma_t = self._to_tensor(sp_gamma)

        obs_t = [self._to_tensor(sp_obs[i]) for i in range(self.num_agents)]
        act_t = [self._to_tensor(sp_actions[i]) for i in range(self.num_agents)]
        next_obs_t = [self._to_tensor(sp_next_obs[i]) for i in range(self.num_agents)]

        # =========================================================
        # Learn causal representation and causal reward
        # =========================================================
        mu, logvar, c, r_hat = self.infer_causal_reward(share_obs_t, act_t)

        causal_recon_loss = F.mse_loss(r_hat, reward_t)
        causal_kl_loss = self.causal_module.kl_loss(mu, logvar)
        causal_loss = causal_recon_loss + self.causal_beta * causal_kl_loss

        self.causal_optimizer.zero_grad()
        causal_loss.backward()
        self.causal_optimizer.step()

        # =========================================================
        # Critic update with causal reward
        # =========================================================
        self.critic.turn_on_grad()

        next_actions = []
        next_logp_actions = []
        for agent_id in range(self.num_agents):
            next_action, next_logp_action = self.actor[agent_id].get_actions_with_logprobs(
                sp_next_obs[agent_id],
                sp_next_available_actions[agent_id],
            )
            next_actions.append(next_action)
            next_logp_actions.append(next_logp_action)

        self.critic.train(
            sp_share_obs,
            sp_actions,
            _t2n(r_hat.detach()),   # causal reward
            sp_done,
            sp_valid_transition,
            sp_term,
            sp_next_share_obs,
            next_actions,
            next_logp_actions,
            sp_gamma,
            self.value_normalizer,
        )

        self.critic.turn_off_grad()

        # =========================================================
        # Actor update with counterfactual credit + entropy
        # =========================================================
        if self.total_it % self.policy_freq == 0:
            self.update_actor_with_counterfactual_advantage(
                sp_share_obs, sp_obs, sp_available_actions
            )

        self.critic.soft_update()
    
    def run(self):
        self.train_episode_rewards = np.zeros(
            self.algo_args["train"]["n_rollout_threads"]
        )
        self.done_episodes_rewards = []
        # warmup
        print("start warmup")
        obs, share_obs, available_actions = self.warmup()
        obs, share_obs, available_actions = self.envs.reset()

        print(" start training")

        steps = (
            self.algo_args["train"]["num_env_steps"]
            // self.algo_args["train"]["n_rollout_threads"]
        )

        update_num = int(  # update number per train
            self.algo_args["train"]["update_per_train"]
        )

        for step in range(1, steps + 1):
            actions = self.get_actions(
                obs, available_actions=available_actions, add_random=True,
            )
            (
                new_obs,
                new_share_obs,
                rewards,
                dones,
                infos,
                new_available_actions,
            ) = self.envs.step(
                actions
            )

            next_obs = new_obs.copy()
            next_share_obs = new_share_obs.copy()
            next_available_actions = new_available_actions.copy()
            data = (
                share_obs,
                obs.transpose(1, 0, 2),
                actions.transpose(1, 0, 2),
                available_actions.transpose(1, 0, 2),
                rewards,
                dones,
                infos,
                next_share_obs,
                next_obs,
                next_available_actions.transpose(1, 0, 2),
            )


            self.insert(data)
            obs = new_obs
            share_obs = new_share_obs
            available_actions = new_available_actions
            if step % self.algo_args["train"]["train_interval"] == 0:
                for _ in range(update_num):
                    self.train()
            if step % self.algo_args["train"]["eval_interval"] == 0:
                cur_step = (
                    self.algo_args["train"]["warmup_steps"]
                    + step * self.algo_args["train"]["n_rollout_threads"]
                )//self.algo_args["train"]["eval_interval"]
               
                print(
                    f"Env {self.args['env']} Task {self.task_name} Algo {self.args['algo']} Exp {self.args['exp_name']} Evaluation at step {cur_step} / {self.algo_args['train']['num_env_steps']}:"
                )
                self.eval(cur_step)
                self.save()

    def restore(self):
        """Restore the model"""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].restore(self.algo_args["train"]["model_dir"], agent_id)
        if not self.algo_args["render"]["use_render"]:
            self.critic.restore(self.algo_args["train"]["model_dir"])
            if self.value_normalizer is not None:
                value_normalizer_state_dict = torch.load(
                    str(self.algo_args["train"]["model_dir"])
                    + "/value_normalizer"
                    + ".pt"
                )
                self.value_normalizer.load_state_dict(value_normalizer_state_dict)
        print("load model success!")     

    def save(self):
        """Save the model"""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].save(self.save_dir, agent_id)
        self.critic.save(self.save_dir)
        if self.value_normalizer is not None:
            torch.save(
                self.value_normalizer.state_dict(),
                str(self.save_dir) + "/value_normalizer" + ".pt",
            )

    @torch.no_grad()
    def eval(self, step):
        """Evaluate the model"""
        eval_episode_rewards = []
        one_episode_rewards = []
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            one_episode_rewards.append([])
            eval_episode_rewards.append([])
        eval_episode = 0
        eval_battles_won = 0

        episode_lens = []

        one_episode_len = np.zeros(
            self.algo_args["eval"]["n_eval_rollout_threads"], dtype=np.int
        )

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        while True:
            eval_actions = self.get_actions(
                eval_obs, available_actions=eval_available_actions, add_random=False, 
                share_obs=eval_share_obs
            )
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                one_episode_rewards[eval_i].append(eval_rewards[eval_i])

            one_episode_len += 1

            eval_dones_env = np.all(eval_dones, axis=1)

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    if "smac" in self.args["env"]:
                        if eval_infos[eval_i][0]["won"]:
                            eval_battles_won += 1
                    eval_episode_rewards[eval_i].append(
                        np.sum(one_episode_rewards[eval_i], axis=0)
                    )
                    one_episode_rewards[eval_i] = []
                    episode_lens.append(one_episode_len[eval_i].copy())
                    one_episode_len[eval_i] = 0


            if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
                # eval_log returns whether the current model should be saved
                eval_episode_rewards = np.concatenate(
                    [rewards for rewards in eval_episode_rewards if rewards]
                )
                eval_avg_rew = np.mean(eval_episode_rewards)
                eval_avg_len = np.mean(episode_lens)
                if "smac" in self.args["env"]:
                    print(
                        "Eval win rate is {}, eval average episode rewards is {}, eval average episode length is {}.".format(
                            eval_battles_won / eval_episode, eval_avg_rew, eval_avg_len
                        )
                    )
                    self.log_file.write(
                        ",".join(
                            map(
                                str,
                                [
                                    step,
                                    eval_avg_rew,
                                    eval_avg_len,
                                    eval_battles_won / eval_episode,
                                ],
                            )
                        )
                        + "\n"
                    )

                self.log_file.flush()
                self.writter.add_scalar(
                    "eval_average_episode_rewards", eval_avg_rew, step
                )

                self.writter.add_scalar(
                    "eval_average_episode_length", eval_avg_len, step
                )
                
                break

        # self.eval_envs.close()

    @torch.no_grad()
    def get_actions(self, obs, available_actions=None, add_random=True, share_obs=None):
        """Get actions for rollout.
        Args:
            obs: (np.ndarray) input observation, shape is (n_threads, n_agents, dim)
            available_actions: (np.ndarray) denotes which actions are available to agent (if None, all actions available),
                                 shape is (n_threads, n_agents, action_number) or (n_threads, ) of None
            add_random: (bool) whether to add randomness
        Returns:
            actions: (np.ndarray) agent actions, shape is (n_threads, n_agents, dim)
        """
        actions = []
        for agent_id in range(self.num_agents):
            action = self.actor[agent_id].get_actions(
                        obs[:, agent_id],
                        available_actions[:, agent_id],
                        add_random,
                    )
            actions.append(
                _t2n(
                    action
                ))
            
        return np.array(actions).transpose(1, 0, 2)

    def warmup(self):
        """Warmup the replay buffer with random actions"""
        warmup_steps = (
            self.algo_args["train"]["warmup_steps"]
            // self.algo_args["train"]["n_rollout_threads"]
        )
        # obs: (n_threads, n_agents, dim)
        # share_obs: (n_threads, n_agents, dim)
        # available_actions: (threads, n_agents, dim)
        obs, share_obs, available_actions = self.envs.reset()

        for _ in range(warmup_steps):
            # action: (n_threads, n_agents, dim)
            actions = self.sample_actions(available_actions)
            (
                new_obs,
                new_share_obs,
                rewards,
                dones,
                infos,
                new_available_actions,
            ) = self.envs.step(actions)
            
            next_obs = new_obs.copy()
            next_share_obs = new_share_obs.copy()
            next_available_actions = new_available_actions.copy()
            data = (
                share_obs,
                obs.transpose(1, 0, 2),
                actions.transpose(1, 0, 2),
                available_actions.transpose(1, 0, 2),
                rewards,
                dones,
                infos,
                next_share_obs,
                next_obs,
                next_available_actions.transpose(1, 0, 2),
            )
            self.insert(data)
            obs = new_obs
            share_obs = new_share_obs
            available_actions = new_available_actions
        return obs, share_obs, available_actions
    
    def insert(self, data):
        (
            share_obs,  # (n_threads, n_agents, share_obs_dim)
            obs,  # (n_agents, n_threads, obs_dim)
            actions,  # (n_agents, n_threads, action_dim)
            available_actions,  # None or (n_agents, n_threads, action_number)
            rewards,  # (n_threads, n_agents, 1)
            dones,  # (n_threads, n_agents)
            infos,  # type: list, shape: (n_threads, n_agents)
            next_share_obs,  # (n_threads, n_agents, next_share_obs_dim)
            next_obs,  # (n_threads, n_agents, next_obs_dim)
            next_available_actions,  # None or (n_agents, n_threads, next_action_number)
        ) = data

        dones_env = np.all(dones, axis=1)  # if all agents are done, then env is done
        reward_env = np.mean(rewards, axis=1).flatten()
        self.train_episode_rewards += reward_env

        # valid_transition denotes whether each transition is valid or not (invalid if corresponding agent is dead)
        # shape: (n_threads, n_agents, 1)
        valid_transitions = 1 - self.agent_deaths

        self.agent_deaths = np.expand_dims(dones, axis=-1)

        # terms use False to denote truncation and True to denote termination
       
        terms = np.full(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            False,
        )
        for i in range(self.algo_args["train"]["n_rollout_threads"]):
            for agent_id in range(self.num_agents):
                if dones[i][agent_id]:
                    if not (
                        "bad_transition" in infos[i][agent_id].keys()
                        and infos[i][agent_id]["bad_transition"] == True
                    ):
                        terms[i][agent_id][0] = True

        for i in range(self.algo_args["train"]["n_rollout_threads"]):
            if dones_env[i]:
                self.done_episodes_rewards.append(self.train_episode_rewards[i])
                self.train_episode_rewards[i] = 0
                self.agent_deaths = np.zeros(
                    (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1)
                )
                if "original_obs" in infos[i][0]:
                    next_obs[i] = infos[i][0]["original_obs"].copy()
                if "original_state" in infos[i][0]:
                    next_share_obs[i] = infos[i][0]["original_state"].copy()

       
        data = (
            share_obs,  # (n_threads, n_agents, share_obs_dim)
            obs,  # (n_agents, n_threads, obs_dim)
            actions,  # (n_agents, n_threads, action_dim)
            available_actions,  # None or (n_agents, n_threads, action_number)
            rewards,  # (n_threads, n_agents, 1)
            np.expand_dims(dones, axis=-1),  # (n_threads, n_agents, 1)
            valid_transitions.transpose(1, 0, 2),  # (n_agents, n_threads, 1)
            terms,  # (n_threads, n_agents, 1)
            next_share_obs,  # (n_threads, n_agents, next_share_obs_dim)
            next_obs.transpose(1, 0, 2),  # (n_agents, n_threads, next_obs_dim)
            next_available_actions,  # None or (n_agents, n_threads, next_action_number)
        )

        self.buffer.insert(data)


    def sample_actions(self, available_actions=None):
        """Sample random actions for warmup.
        Args:
            available_actions: (np.ndarray) denotes which actions are available to agent (if None, all actions available),
                                 shape is (n_threads, n_agents, action_number) or (n_threads, ) of None
        Returns:
            actions: (np.ndarray) sampled actions, shape is (n_threads, n_agents, dim)
        """
        actions = []
        for agent_id in range(self.num_agents):
            action = []
            for thread in range(self.algo_args["train"]["n_rollout_threads"]):
                if available_actions[thread] is None:
                    action.append(self.action_spaces[agent_id].sample())
                else:
                    action.append(
                        Categorical(
                            torch.tensor(available_actions[thread, agent_id, :])
                        ).sample()
                    )
            actions.append(action)
        if self.envs.action_space[agent_id].__class__.__name__ == "Discrete":
            return np.expand_dims(np.array(actions).transpose(1, 0), axis=-1)

        return np.array(actions).transpose(1, 0, 2)
