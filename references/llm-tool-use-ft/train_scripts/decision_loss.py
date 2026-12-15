"""Optional decision weighting for pre-masked Qwen assistant turns."""
import re

# N12 arguments are flat objects. Match only the generated turn.
FIELDS = re.compile(r'"(?:name|arguments|status|action_code)"\s*:\s*("(?:[^"\\]|\\.)*"|\{[^{}]*\})')


def weights(text, offsets):
    spans = [(m.start(), m.end(), 1.5) for m in re.finditer(r"</?tool_call>", text)]
    spans.extend((*m.span(1), 2.0) for m in FIELDS.finditer(text))
    return [max((w for a, b, w in spans if i < b and j > a), default=1.0)
            for i, j in offsets]


def collate(rows, pad_id):
    import torch
    length = max(len(r["input_ids"]) for r in rows)
    batch = {}
    for key, pad in (("input_ids", pad_id), ("labels", -100), ("loss_weights", 0.0)):
        batch[key] = torch.tensor([r[key] + [pad] * (length - len(r[key])) for r in rows])
    batch["attention_mask"] = torch.arange(length)[None, :] < torch.tensor(
        [len(r["input_ids"]) for r in rows])[:, None]
    return batch


def decision_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
    import torch.nn.functional as F
    labels = inputs["labels"][:, 1:]
    mask = labels != -100
    # Compute the vocabulary projection only where at least one row has a target.
    positions = mask.any(dim=0).nonzero().flatten()
    outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                    logits_to_keep=positions, use_cache=False)
    logits = outputs.logits[mask[:, positions]]
    losses = F.cross_entropy(logits.float(), labels[mask], reduction="none")
    weighted = losses * inputs["loss_weights"][:, 1:][mask]
    loss = weighted.sum() / (num_items_in_batch if num_items_in_batch is not None else mask.sum())
    return (loss, outputs) if return_outputs else loss
