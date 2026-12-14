

# R16 prototype appended after an exact copy of the authorized R12 fallback.
# The baseline extension/build paths are renamed only inside this standalone copy.
class Model(_R12Model):
    def forward(self, x, expert_ids, expert_weights):
        T, H, K, E, I = x.shape[0], x.shape[1], self.top_k, self.E, self.I
        if (T <= 16 or T > 1024 or H != 4096 or I != 2048
                or not (x.is_contiguous() and expert_ids.is_contiguous()
                        and expert_weights.is_contiguous())):
            return super().forward(x, expert_ids, expert_weights)
        if not self._ready:
            self._prepare()
        flat = expert_ids.reshape(-1)
        counts = torch.bincount(flat, minlength=E).to(torch.int32)
        active = torch.nonzero(counts, as_tuple=True)[0]
        counts = counts[active]
        order = torch.argsort(flat)
        M = int((((counts.max() + 15) // 16) * 16).item())
        within = torch.arange(M, device=x.device, dtype=torch.int32).unsqueeze(0)
        valid = within < counts[:, None]
        safe = torch.minimum(within, (counts[:, None] - 1).clamp_min(0))
        offsets = (counts.cumsum(0) - counts).to(torch.int64)
        source_flat = order[offsets[:, None] + safe]
        A = active.numel()
        w1 = self.w1_routed if A == E else self.w1_routed[active]
        w2 = self.w2_routed if A == E else self.w2_routed[active]
        gu = torch.zeros(A, M, 2 * I, device=x.device, dtype=torch.bfloat16)
        hidden = torch.empty(A, M, I, device=x.device, dtype=torch.bfloat16)
        down = torch.empty(A, M, H, device=x.device, dtype=torch.bfloat16)
        _r16.gate_up(x, w1, source_flat.contiguous(), valid.contiguous(), gu, A, K)
        _r16.swiglu(gu, hidden)
        _r16.down(hidden, w2, down, A)
        accum = torch.zeros(T, H, device=x.device, dtype=torch.float32)
        _r16.scatter(down, source_flat.contiguous(), expert_weights.reshape(-1),
                     valid.contiguous(), accum, K)
        sx = x if T % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -T % 16))
        gs = torch.matmul(sx, self._w1s)
        hs = nn.functional.silu(gs[:, :I]) * gs[:, I:]
        shared = torch.matmul(hs, self._w2s)
        return (accum + shared[:T]).to(torch.bfloat16)
