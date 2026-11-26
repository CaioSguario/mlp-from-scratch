if __package__ and "." in __package__:
    from ..Tensor import Tensor
else:
    from Tensor import Tensor


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Mean cross-entropy for a batch of logits and one-hot or soft targets."""
    if len(logits.shape) != 2 or logits.shape != targets.shape or 0 in logits.shape:
        raise ValueError("Logits and targets must have matching nonempty batch shapes.")

    log_probs = logits.log_softmax()
    return (targets * log_probs).sum(axis=1).mean() * -1.0
