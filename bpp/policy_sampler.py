import torch
from torch.distributions import Categorical
import numba
import numpy as np

CAPACITY = 1

@numba.njit()
def count_last_zero(x: np.ndarray):
    ret = np.zeros(len(x),)
    n, m = x.shape
    for i in range(n):
        count = 0
        for j in range(m-1, -1, -1):
            if x[i][j] == 0:
                count += 1
            else:
                ret[i] = count
                break
    return ret

@numba.njit()
def cal_fitness(s: np.ndarray, demand: np.ndarray, n_bins: np.ndarray):
    ret = np.zeros(len(s),)
    n, m =  s.shape
    for i in range(n):
        f = 0
        sub_f = 0
        for j in range(1, m):
            if s[i, j] != 0: # not dummy node
                sub_f += demand[s[i, j]]
            else:
                f += sub_f ** 2
                sub_f = 0
        ret[i] = f / n_bins[i]
    return ret

class PolicySampler:
    def __init__(
        self,
        demand,
        capacity=CAPACITY,
        n_ants=20,
        heuristic=None,
        device='cpu',
    ):
        self.problem_size = len(demand)
        self.demand = demand
        self.capacity = capacity
        self.n_ants = n_ants
        self.device = device
        
        # Heuristic is the policy output (matrix)
        self.heuristic = self.demand.unsqueeze(0).repeat(len(demand), 1) if heuristic is None else heuristic
        self.heuristic[:, 0] = 1e-5 # Depot/Dummy node heuristic

    def sample(self, invtemp=1.0, return_sol=False):
        sols, log_probs = self.gen_sol(invtemp=invtemp, require_prob=True)
        objs = self.gen_sol_objs(sols)

        if return_sol:
            return objs, log_probs, sols
        else:
            return objs, log_probs

    def gen_sol_objs(self, sols: torch.Tensor):
        u = sols.permute(1, 0).cpu().numpy()  # shape: (n_ants, max_seq_len)
        last_zeros = count_last_zero(u)
        n_bins = u.shape[1] - last_zeros - self.problem_size + 1  # number of bins
        fit = cal_fitness(u, self.demand.cpu().numpy(), n_bins)
        return torch.tensor(fit, device=self.device)

    def gen_sol(self, invtemp=1.0, require_prob=False, sols=None):
        actions = torch.zeros((self.n_ants,), dtype=torch.long, device=self.device)
        visit_mask = torch.ones(size=(self.n_ants, self.problem_size), device=self.device)
        visit_mask = self.update_visit_mask(visit_mask, actions)
        used_capacity = torch.zeros(size=(self.n_ants,), device=self.device)

        used_capacity, capacity_mask = self.update_capacity_mask(actions, used_capacity)
        
        sols_list = [actions]
        log_probs_list = []
        
        done = self.check_done(visit_mask, actions)

        i = 0
        while not done:
            actions, log_probs = self.pick_move(
                actions, visit_mask, capacity_mask, require_prob, invtemp, sols[i + 1] if sols is not None else None
            )

            sols_list.append(actions)
            if require_prob:
                log_probs_list.append(log_probs)
                visit_mask = visit_mask.clone()
            visit_mask = self.update_visit_mask(visit_mask, actions)
            used_capacity, capacity_mask = self.update_capacity_mask(actions, used_capacity)
            done = self.check_done(visit_mask, actions)
            i += 1

        if require_prob:
            return torch.stack(sols_list), torch.stack(log_probs_list)
        else:
            return torch.stack(sols_list)

    def pick_move(self, prev, visit_mask, capacity_mask, require_prob, invtemp=1.0, guiding_node=None):
        # No pheromone, just heuristic (policy)
        heuristic = self.heuristic[prev]  # shape: (n_ants, p_size)
        mask = visit_mask * capacity_mask
        
        # dist = (heuristic ** invtemp) * mask
        # Note: In ACO, it was (pheromone**alpha * heuristic**beta) ** invtemp
        # Here we just use heuristic ** invtemp
        dist = (heuristic ** invtemp) * mask
        
        dist = dist / (dist.sum(dim=1, keepdim=True) + 1e-10)
        dist = Categorical(dist)
        
        actions = dist.sample() if guiding_node is None else guiding_node
        log_probs = dist.log_prob(actions) if require_prob else None
        return actions, log_probs
    
    def update_visit_mask(self, visit_mask, actions):
        visit_mask[torch.arange(self.n_ants, device=self.device), actions] = 0
        visit_mask[:, 0] = 1  # depot can be revisited with one exception
        visit_mask[(actions == 0) * (visit_mask[:, 1:] != 0).any(dim=1), 0] = 0  # one exception is here
        return visit_mask
    
    def update_capacity_mask(self, cur_nodes, used_capacity):
        capacity_mask = torch.ones(size=(self.n_ants, self.problem_size), device=self.device)
        # update capacity
        used_capacity[cur_nodes == 0] = 0
        used_capacity = used_capacity + self.demand[cur_nodes]

        # update capacity_mask
        remaining_capacity = self.capacity - used_capacity # (n_ants,)
        remaining_capacity_repeat = remaining_capacity.unsqueeze(-1).repeat(1, self.problem_size) # (n_ants, p_size)
        demand_repeat = self.demand.unsqueeze(0).repeat(self.n_ants, 1) # (n_ants, p_size)
        capacity_mask[demand_repeat > remaining_capacity_repeat] = 0

        return used_capacity, capacity_mask

    def check_done(self, visit_mask, actions):
        return (visit_mask[:, 1:] == 0).all() and (actions == 0).all()
