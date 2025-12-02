import torch
from torch.distributions import Categorical

class PolicySampler:
    def __init__(
        self,
        distances: torch.Tensor,
        demand: torch.Tensor,
        capacity=1.0,
        n_ants=20,
        heuristic: torch.Tensor | None = None,
        device='cpu',
    ):
        self.problem_size = len(distances)
        self.distances = distances
        self.demand = demand
        self.capacity = capacity
        self.n_ants = n_ants
        self.device = device
        self.heuristic = heuristic if heuristic is not None else 1 / (distances + 1e-10)

    def sample(self, invtemp=1.0):
        paths, log_probs = self.gen_path(require_prob=True, invtemp=invtemp)
        costs = self.gen_path_costs(paths)
        return costs, log_probs, paths

    def gen_path(self, require_prob=False, invtemp=1.0, paths=None):
        actions = torch.zeros((self.n_ants,), dtype=torch.long, device=self.device)
        visit_mask = torch.ones(size=(self.n_ants, self.problem_size), device=self.device)
        visit_mask = self.update_visit_mask(visit_mask, actions)
        used_capacity = torch.zeros(size=(self.n_ants,), device=self.device)

        used_capacity, capacity_mask = self.update_capacity_mask(actions, used_capacity)

        # No pheromone, just heuristic
        prob_mat = self.heuristic 
        prev = actions

        paths_list = [actions]
        log_probs_list = []
        done = self.check_done(visit_mask, actions)

        i = 0
        while not done:
            selected = paths[i + 1] if paths is not None else None
            actions, log_probs = self.pick_move(prob_mat[prev], visit_mask, capacity_mask, require_prob, invtemp, selected)
            paths_list.append(actions)
            if require_prob:
                log_probs_list.append(log_probs)
                visit_mask = visit_mask.clone()
            visit_mask = self.update_visit_mask(visit_mask, actions)
            used_capacity, capacity_mask = self.update_capacity_mask(actions, used_capacity)

            done = self.check_done(visit_mask, actions)
            prev = actions
            i += 1

        if require_prob:
            return torch.stack(paths_list), torch.stack(log_probs_list)
        else:
            return torch.stack(paths_list)

    def pick_move(self, dist, visit_mask, capacity_mask, require_prob, invtemp=1.0, selected=None):
        # dist is heuristic values (0-1)
        # Calculate logits: log(dist^invtemp * mask) = invtemp * log(dist) + log(mask)
        
        # Avoid log(0)
        logits = torch.log(dist + 1e-20) * invtemp
        
        # Apply mask
        mask = visit_mask * capacity_mask
        logits[mask == 0] = float('-inf')
        
        dist = Categorical(logits=logits)
        actions = selected if selected is not None else dist.sample()
        log_probs = dist.log_prob(actions) if require_prob else None
        return actions, log_probs

    def update_visit_mask(self, visit_mask, actions):
        visit_mask[torch.arange(self.n_ants, device=self.device), actions] = 0
        visit_mask[:, 0] = 1 # depot can be revisited
        visit_mask[(actions==0) * (visit_mask[:, 1:]!=0).any(dim=1), 0] = 0
        return visit_mask
    
    def update_capacity_mask(self, cur_nodes, used_capacity):
        capacity_mask = torch.ones(size=(self.n_ants, self.problem_size), device=self.device)
        used_capacity[cur_nodes==0] = 0
        used_capacity = used_capacity + self.demand[cur_nodes]
        remaining_capacity = self.capacity - used_capacity
        remaining_capacity_repeat = remaining_capacity.unsqueeze(-1).repeat(1, self.problem_size)
        demand_repeat = self.demand.unsqueeze(0).repeat(self.n_ants, 1)
        capacity_mask[demand_repeat > remaining_capacity_repeat + 1e-10] = 0
        return used_capacity, capacity_mask
    
    def check_done(self, visit_mask, actions):
        return (visit_mask[:, 1:] == 0).all() and (actions == 0).all()

    def gen_path_costs(self, paths):
        u = paths.permute(1, 0) # shape: (n_ants, max_seq_len)
        v = torch.roll(u, shifts=-1, dims=1)  
        return torch.sum(self.distances[u[:, :-1], v[:, :-1]], dim=1)
