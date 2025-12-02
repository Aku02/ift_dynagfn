import torch
from torch.distributions import Categorical


class PolicySampler:
    def __init__(
        self,
        distances: torch.Tensor,
        n_ants=20,
        heuristic: torch.Tensor | None = None,
        device='cpu',
        start_node=None,
    ):
        self.problem_size = len(distances)
        self.distances = distances
        self.n_ants = n_ants
        self.device = device
        self.start_node = start_node
        self.heuristic = heuristic if heuristic is not None else 1 / (distances + 1e-10)

    def sample(self, invtemp=1.0):
        paths, log_probs = self.gen_path(require_prob=True, invtemp=invtemp)
        costs = self.gen_path_costs(paths)
        return costs, log_probs, paths

    def gen_path(self, require_prob=False, invtemp=1.0, paths=None):
        """
        Tour construction for all ants without ACO (just policy-based)
        Returns:
            paths: torch tensor with shape (problem_size, n_ants), paths[:, i] is the constructed tour of the ith ant
            log_probs: torch tensor with shape (problem_size, n_ants), log_probs[i, j] is the log_prob of the ith action of the jth ant
        """
        if paths is None:
            if self.start_node is None:
                start = torch.randint(low=0, high=self.problem_size, size=(self.n_ants,), device=self.device)
            else:
                start = torch.ones((self.n_ants,), dtype=torch.long, device=self.device) * self.start_node
        else:
            start = paths[0]
        
        paths_list = [start]  # paths_list[i] is the ith move (tensor) for all ants

        initial_prob = torch.ones(self.n_ants, device=self.device) * (1 / self.problem_size)
        log_probs_list = [initial_prob.log()]  # log_probs_list[i] is the ith log_prob (tensor) for all ants' actions

        mask = torch.ones(size=(self.n_ants, self.problem_size), device=self.device)
        index = torch.arange(self.n_ants, device=self.device)
        mask[index, start] = 0

        prev = start
        for i in range(self.problem_size - 1):
            # No pheromone, just heuristic
            dist = (self.heuristic[prev] ** invtemp) * mask
            dist = dist / dist.sum(dim=1, keepdim=True)  # Normalize
            dist = Categorical(probs=dist)
            actions = paths[i + 1] if paths is not None else dist.sample()  # shape: (n_ants,)
            paths_list.append(actions)
            if require_prob:
                log_probs = dist.log_prob(actions)  # shape: (n_ants,)
                log_probs_list.append(log_probs)
                mask = mask.clone()
            prev = actions
            mask[index, actions] = 0

        if require_prob:
            return torch.stack(paths_list), torch.stack(log_probs_list)
        else:
            return torch.stack(paths_list)

    def gen_path_costs(self, paths):
        """
        Args:
            paths: torch tensor with shape (problem_size, n_ants)
        Returns:
            Lengths of paths: torch tensor with shape (n_ants,)
        """
        assert paths.shape == (self.problem_size, self.n_ants)
        u = paths.T  # shape: (n_ants, problem_size)
        v = torch.roll(u, shifts=1, dims=1)  # shape: (n_ants, problem_size)
        return torch.sum(self.distances[u, v], dim=1)

