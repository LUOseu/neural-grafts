"""Paired output and internal interventions over one frozen Qwen runtime."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np

from contrastive_runtime import ContrastiveRuntime


def finite_array(array, shape, name):
    data = np.asarray(array)
    if (data.shape != shape or not np.issubdtype(data.dtype, np.number)
            or not np.isrealobj(data) or not np.isfinite(data).all()):
        raise ValueError(f'{name} must be a finite numeric array with shape {shape}')
    return data


@dataclass(frozen=True)
class OutputIntervention:
    """Apply scale * (bias + ((hidden - mean_hidden) @ left) @ right)."""

    bias: np.ndarray
    left: np.ndarray = None
    right: np.ndarray = None
    mean_hidden: np.ndarray = None
    scale: float = 1.

    def validate(self, hidden_size, vocab_size):
        finite_array(self.bias, (vocab_size,), 'Output bias')
        if not np.isfinite(self.scale):
            raise ValueError('Output scale must be finite')
        if (self.left is None) != (self.right is None):
            raise ValueError('Output factors must be provided together')
        if self.left is None:
            if self.mean_hidden is not None:
                raise ValueError('An unconditional output bias does not consume a hidden mean')
            return
        left = np.asarray(self.left)
        if left.ndim != 2 or left.shape[1] < 1:
            raise ValueError('Output left factor must have a nonempty rank dimension')
        rank = left.shape[1]
        finite_array(left, (hidden_size, rank), 'Output left factor')
        finite_array(self.right, (rank, vocab_size), 'Output right factor')
        if self.mean_hidden is not None:
            finite_array(self.mean_hidden, (hidden_size,), 'Output hidden mean')


@dataclass(frozen=True)
class ProjectionDelta:
    """Unmerged affine-free low-rank weight update for one transformer projection."""

    down: np.ndarray
    up: np.ndarray
    scale: float = 1.


class InterventionRuntime(ContrastiveRuntime):
    """Shares the same sampler, KV cache, scorer, and ticket IDs across all arms."""

    @contextmanager
    def _interventions(self, *, output_control=None, lowrank=None):
        torch = self.torch
        with torch.inference_mode(), ExitStack() as hooks:
            if output_control is not None:
                head = self.model.get_output_embeddings()
                output_control.validate(head.in_features, head.out_features)
                cast = lambda array: torch.as_tensor(array, device=self.device, dtype=torch.float32)
                bias = cast(output_control.bias)
                left = cast(output_control.left) if output_control.left is not None else None
                right = cast(output_control.right) if output_control.right is not None else None
                mean = cast(output_control.mean_hidden) if output_control.mean_hidden is not None else 0.

                def alter_logits(_module, inputs, logits):
                    delta = bias if left is None else bias + ((inputs[0].float() - mean) @ left) @ right
                    return logits.float() + output_control.scale * delta

                hooks.callback(head.register_forward_hook(alter_logits).remove)
            if lowrank:
                modules = dict(self.model.named_modules())
                for name, delta in lowrank.items():
                    module = modules.get(name)
                    if not name.startswith('model.layers.') or not isinstance(module, torch.nn.Linear):
                        raise ValueError(f'Low-rank update requires a linear decoder projection: {name}')
                    hooks.callback(self._attach_projection(module, delta).remove)
            yield

    def _attach_projection(self, module, delta):
        torch = self.torch
        down = np.asarray(delta.down)
        if down.ndim != 2 or down.shape[0] < 1 or not np.isfinite(delta.scale):
            raise ValueError('Low-rank factors require a nonempty rank axis and finite scale')
        rank = down.shape[0]
        down = finite_array(down, (rank, module.in_features), 'Projection down factor')
        up = finite_array(delta.up, (module.out_features, rank), 'Projection up factor')
        down = torch.as_tensor(down, device=self.device, dtype=module.weight.dtype)
        up = torch.as_tensor(up, device=self.device, dtype=module.weight.dtype)

        def apply(_module, inputs, output):
            update = torch.nn.functional.linear(torch.nn.functional.linear(inputs[0], down), up)
            return output + delta.scale * update

        return module.register_forward_hook(apply)

    def generate(self, panel, assignments, *, output_control=None, lowrank=None, **kwargs):
        with self._interventions(output_control=output_control, lowrank=lowrank):
            return super().generate(panel, assignments, **kwargs)

    @contextmanager
    def _teacher_steering(self, steering, start):
        # The cached decode shifts the final prompt token and every evaluated
        # continuation token. The dense causal pass applies the same positions.
        with ExitStack() as hooks:
            for layer, direction in self._prepare_steering(steering).items():
                def shift(_module, _inputs, output, direction=direction):
                    stream = output[0] if isinstance(output, tuple) else output
                    stream = stream.clone()
                    stream[:, start:, :] += direction
                    return (stream, *output[1:]) if isinstance(output, tuple) else stream
                hooks.callback(self.blocks[layer].register_forward_hook(shift).remove)
            yield

    def _teacher_pair(self, panel, question, tokens, positions, steering, lowrank, output_control):
        torch = self.torch
        model = self.model
        encoded = self.tokenizer([self.prompts[panel][question]], return_tensors='pt',
                                 padding=False, add_special_tokens=False)
        prompt_ids = encoded.input_ids[0, encoded.attention_mask[0].bool()].tolist()
        start = len(prompt_ids) - 1
        token_ids = prompt_ids + list(tokens[:max(positions)])
        context_limit = getattr(model.config, 'max_position_embeddings', None)
        if start < 0 or isinstance(context_limit, int) and len(token_ids) > context_limit:
            raise ValueError('Empty prompt or matched prefix exceeds the model context')
        input_ids = torch.tensor([token_ids], device=self.device)
        attention_mask = torch.ones_like(input_ids)
        selected = torch.tensor([start + offset for offset in positions], device=self.device)

        def read_hidden():
            result = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return result.last_hidden_state[0, selected]

        head = model.get_output_embeddings()
        with torch.inference_mode():
            base_hidden = read_hidden()
            base_logits = head(base_hidden).float()
            with self._interventions(output_control=output_control, lowrank=lowrank), self._teacher_steering(steering, start):
                # Output-only controllers reuse the unmodified unembedding input.
                treated_hidden = read_hidden() if steering or lowrank else base_hidden
                treated_logits = head(treated_hidden).float()
            shift = treated_logits - base_logits
            shift -= shift.mean(dim=-1, keepdim=True)
            return tuple(x.float().cpu().numpy() for x in (base_hidden, base_logits, treated_logits, shift))

    def matched_prefixes(self, panel, assignments, *, steering=None, lowrank=None, output_control=None):
        """Collect sparse positions from fixed, token-identical causal prefixes.

        An assignment (q, token_ids, positions) collects the logits predicting
        each position p after observing prompt + token_ids[:p]. All metadata and
        arrays follow the caller's order. Supply bounded chunks: every selected
        position includes full-vocabulary FP32 logits for both conditions.
        """
        results, qids, offsets = [], [], []
        for question, tokens, positions in assignments:
            if (not 0 <= question < len(self.prompts[panel]) or len(positions) == 0
                    or any(not isinstance(p, (int, np.integer)) or not 0 <= p <= len(tokens) for p in positions)):
                raise ValueError('Invalid matched-prefix question or continuation position')
            results.append(self._teacher_pair(panel, question, tokens, positions, steering, lowrank, output_control))
            qids.extend([question] * len(positions))
            offsets.extend(positions)
        if not results:
            raise ValueError('At least one matched prefix is required')
        arrays = dict(zip(('hidden', 'base_logits', 'treatment_logits', 'centered_delta'),
                          (np.concatenate(parts) for parts in zip(*results))))
        return arrays | {'qids': np.asarray(qids), 'positions': np.asarray(offsets)}
