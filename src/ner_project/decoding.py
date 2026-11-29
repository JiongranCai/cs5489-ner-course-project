"""Word-level independent and BIO-constrained linear-chain output heads."""

import torch
from torch import nn
from torch.nn import functional as F


class BIOHead(nn.Module):
    """Transition matrices use [previous, current]. Masks are left-aligned."""

    def __init__(self, tags, learn_transitions=False):
        super().__init__()
        self.learn_transitions = learn_transitions
        start = [not tag.startswith("I-") for tag in tags]
        legal = [
            [not cur.startswith("I-") or prev in ("B-" + cur[2:], cur) for cur in tags]
            for prev in tags
        ]
        self.register_buffer("initial_mask", torch.tensor(start))
        self.register_buffer("transition_mask", torch.tensor(legal))
        for name, shape in (("initial", (len(tags),)), ("transition", (len(tags), len(tags))),
                            ("final", (len(tags),))):
            values = torch.zeros(shape)
            if learn_transitions:
                self.register_parameter(name, nn.Parameter(values))
            else:
                self.register_buffer(name, values)

    def _scores(self):
        return (self.initial.masked_fill(~self.initial_mask, -torch.inf),
                self.transition.masked_fill(~self.transition_mask, -torch.inf))

    def loss(self, logits, tags, mask):
        """Token-normalized negative log likelihood for either objective."""
        logits = logits.float()
        if not self.learn_transitions:
            return F.cross_entropy(logits[mask], tags[mask])
        initial, transitions = self._scores()
        emissions = logits.gather(2, tags.unsqueeze(-1)).squeeze(-1)
        gold = (emissions * mask).sum(1) + initial[tags[:, 0]]
        edge_scores = transitions[tags[:, :-1], tags[:, 1:]]
        gold = gold + edge_scores.masked_fill(~mask[:, 1:], 0).sum(1)
        last_tags = tags.gather(1, mask.sum(1, keepdim=True) - 1).squeeze(1)
        gold = gold + self.final[last_tags]

        scores = initial + logits[:, 0]
        for pos in range(1, logits.shape[1]):
            paths = scores.unsqueeze(2) + transitions
            next_scores = torch.logsumexp(paths, dim=1) + logits[:, pos]
            scores = torch.where(mask[:, pos, None], next_scores, scores)
        partition = torch.logsumexp(scores + self.final, dim=1)
        return (partition - gold).sum() / mask.sum()

    @torch.no_grad()
    def decode(self, logits, mask, constrained=True):
        logits = logits.float()
        lengths = mask.sum(1).tolist()
        if not constrained:
            if self.learn_transitions:
                raise ValueError("The CRF uses constrained Viterbi decoding.")
            return [row[:size] for row, size in zip(logits.argmax(-1).tolist(), lengths)]

        initial, transitions = self._scores()
        scores = logits[:, 0] + initial
        backpointers = []
        for pos in range(1, logits.shape[1]):
            best, previous = (scores.unsqueeze(2) + transitions).max(1)
            scores = torch.where(mask[:, pos, None], best + logits[:, pos], scores)
            backpointers.append(previous)
        last = (scores + self.final).argmax(1).tolist()
        history = torch.stack(backpointers, 1).cpu().tolist() if backpointers else None
        paths = []
        for i, size in enumerate(lengths):
            path = [last[i]]
            for pos in reversed(range(size - 1)):
                path.append(history[i][pos][path[-1]])
            paths.append(path[::-1])
        return paths
