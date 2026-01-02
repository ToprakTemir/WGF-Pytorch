Initialize actor as pretrained diffusion policy πθ (a|s, k, x_k) with parameters θ
( which was trained with offline dataset D_off using BC loss L_BC(θ) )
Initialize target actor πθ̄ (a|s, k, x_k) where θ̄ ← θ
Initialize critic Qw (s, k, x_k, x_(k-1)) with parameters w
!! Structure of Q might needed to be changed, check that part !!
Initialize target critic Qw̄ (s, k, x_k, x_(k-1)) with parameters w̄ ← w 
Initialize replay buffer D.

for each episode do (main iteration loop)
    Initialize state s0
    πθ_old = πθ
    Initialize state s̄_t̄(0,K) = (s_0 , a_0^K) in MDP (s_0 is observed state, a_0^K is Gausian noise).
    for environment step t = 0 to T-1 do
        for denoising step k = K − 1 to 0 do
            Sample the next denoised action ā_t̄(t,k) = a_t^k ∼ π_θ^old(a | s_t, k+1, x_(k+1)) .
            if k = 0 then
                Run a_t^0 in the environment and observe R̄_t̄(t,0) and s̄_t̄(t+1,K) .
                Add (0, s̄_t̄(t,0) , ā_t̄(t,0) , R̄_t̄(t,0), K, s̄_t̄(t+1,K)) to D
            else
                Set R̄_t̄(t,k) = 0 and s̄_t̄(t,k−1) = (s_t , a_t^k ).
                Add (k, s̄_t̄(t,k) , ā_t̄(t,k) , R̄_t̄(t,k), k-1, s̄_t̄(t,k-1)) to D 
                # Isn't the action of s̄_t̄(t,k-1) indeed ā_t̄(t,k), lol
            # (In real code, the implementation way might be different)
        end for
    end for

    if length(D) ≥ batch_size then
        for update = 1 to num_update do
            [
            Sample a mini-batch of transitions in the form (k, s̄_t̄(t,k) , ā_t̄(t,k) , R̄_t̄(t,k), k-1, { s̄_t̄(t,k-1) if k != 0 else s̄_t̄(t+1,K) }) from D
            # Change and check the buffer structure accordingly

            Sample ā'_t̄(t,k),i ∼ πθ̄ (a|k, s̄_t̄(t,k) ) N times (for i in range N)
            Calculate y = R̄_t̄(t,0) + gamma * 1/N * ∑_i( Qw̄(k, s̄_t̄(t,k), ā'_t̄(t,k),i) )
            # Note that s̄_t̄(t,k) also contains the previous action in Q, check this
            # G*mini recommends dynamic gamma depending on boundary cases, sth like 1 for internals and 0.99 for boundaries, does it make sense? can you check that part

            Update critic:
            w ← w − β_Q * ∇_w[ 1/2 * (Qw (k, s̄_t̄(t,k) , ā_t̄(t,k)) − y)^2 ]

            Update actor (with action sampling):
            for i = 1 to N (Number of action samples) do
                Sample ā'_t̄(t,k)_i ∼ πθ(a|k, s̄_t̄(t,k) )
                Calculate policy gradient for the sampled action:
                g_i = ∇¯_θ ∇_a log πθ(ā'_t̄(t,k)_i |k, s̄_t̄(t,k)) ∇_a Q_w(k, s̄_t̄(t,k) ,ā'_t̄(t,k),i) // WPO Update
                - where ∇¯µ = Σ * ∇_µ and ∇¯Σ = 1/2 * Σ * ∇_Σ
            end for
            Update actor using the average gradient:
            θ ← θ + β_π (1/N (∑i=1 to N) gi − α∇θ DKL [πθ̄ ||πθ ])
            ]
            Update target networks:
            if t mod TARGET PERIOD = 0 then
                Update target networks (hard update):
                θ̄ ← θ, w̄ ← w
            end if
            st ← st+1
        end for
    end if
end for





------------------------------------------------------------
with torch.no_grad():
            obs_trajs["state"] = (torch.from_numpy(obs_trajs["state"]).float().to(self.device))

            # A.1: Calculate q_value and logprobs
            # (split into batches to prevent out of memory)
            num_split = math.ceil(self.n_envs * self.n_steps / self.logprob_batch_size)
            obs_ts = [{} for _ in range(num_split)]
            obs_k = einops.rearrange(obs_trajs["state"],"s e ... -> (s e) ...",)
            obs_ts_k = torch.split(obs_k, self.logprob_batch_size, dim=0)
            
            for i, obs_t in enumerate(obs_ts_k):
                obs_ts[i]["state"] = obs_t
            
            q_values_trajs = np.empty((0, self.n_envs))
            for obs in obs_ts:
                q_values = self.model.critic(obs).cpu().numpy().flatten() # Sampling fron critic model???
                q_values_trajs = np.vstack((q_values_trajs, q_values.reshape(-1, self.n_envs)))
            chains_t = einops.rearrange(torch.from_numpy(chains_trajs).float().to(self.device),"s e t h d -> (s e) t h d",)
            chains_ts = torch.split(chains_t, self.logprob_batch_size, dim=0)
            logprobs_trajs = np.empty((0,self.model.ft_denoising_steps,self.horizon_steps,self.action_dim,))
            for obs, chains in zip(obs_ts, chains_ts):
                logprobs = self.model.get_logprobs(obs, chains).cpu().numpy()
                logprobs_trajs = np.vstack((logprobs_trajs,logprobs.reshape(-1, *logprobs_trajs.shape[1:]),))
            # DPPO code calculated advantage function here, I think mine should be
            # somewhat different

        # k for environment step
        obs_k = {"state": einops.rearrange(obs_trajs["state"],"s e ... -> (s e) ...",)}
        chains_k = einops.rearrange(torch.tensor(chains_trajs, device=self.device).float(),"s e t h d -> (s e) t h d",)
        q_values_k = (torch.tensor(q_values_trajs, device=self.device).float().reshape(-1))
        # DPPO also had returns_trajs and advantages_trajs here, mine will probably be different
        logprobs_k = torch.tensor(logprobs_trajs, device=self.device).float()