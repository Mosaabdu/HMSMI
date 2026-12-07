import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Silu(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

# --------------------------
# 2. MambaBlock (input-driven SSM, bidirectional)
# --------------------------
class MambaBlock(nn.Module):
    """Linear-time SSM with input drive and learned step size.
    h_t = A*h_{t-1} + B_t*u_t
    y_t = C*h_t
    where A is diagonal in continuous time, discretized with Δ_t via exp(Δ_t A).
    """
    def __init__(self, d_model=126, d_state=16, d_conv=4, expand=1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand

        # token mixing
        self.in_proj = nn.Linear(d_model, self.d_inner)
        self.dwconv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                 padding=d_conv // 2, groups=self.d_inner)
        self.act = Silu()
        self.norm = nn.LayerNorm(d_model)

        # time-varying parameters
        self.proj_B = nn.Linear(self.d_inner, d_state)       # B_t
        self.proj_D = nn.Linear(self.d_inner, d_state)       # Δ_t (step size)
        self.proj_U = nn.Linear(self.d_inner, d_state, bias=False)  # u_t
        self.proj_C = nn.Linear(d_state, self.d_inner, bias=False)  # C
        self.softplus = nn.Softplus()

        # diagonal continuous-time A
        self.A = nn.Parameter(torch.full((d_state,), -0.1))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def _scan(self, u, B_t, C_w, Delta_t):
        """Single-direction scan.
        u, B_t, Delta_t: (B, L, Nstate)
        C_w: (B, Dinner, Nstate)
        returns Y: (B, L, Dinner)
        """
        Bsz, L, N = u.shape
        A_cont = self.A.view(1, 1, N)
        A_disc = torch.exp(Delta_t * A_cont)                  # (B,L,N)
        eps = 1e-6
        B_disc = (A_disc - 1.0) / (A_cont + eps) * Delta_t    # (B,L,N)
        B_disc = B_disc * B_t

        h = torch.zeros(Bsz, N, device=u.device, dtype=u.dtype)
        ys = []
        for t in range(L):
            h = A_disc[:, t] * h + B_disc[:, t] * u[:, t]
            y_t = torch.bmm(C_w, h.unsqueeze(-1)).squeeze(-1)  # (B, Dinner)
            ys.append(y_t)
        return torch.stack(ys, dim=1)

    def forward(self, x):  # x: (B, L, D)
        residual = x
        x = self.norm(x)
        z = self.in_proj(x)                                   # (B,L,Dinner)
        zc = self.dwconv(z.transpose(1, 2)).transpose(1, 2)   # (B,L',Dinner)
        # Even kernels (e.g., 4) produce L' = L + 1 due to padding; crop to match L
        if zc.size(1) != z.size(1):
            if zc.size(1) > z.size(1):
                zc = zc[:, :z.size(1), :]
            else:
                pad = z.size(1) - zc.size(1)
                zc = F.pad(zc, (0, 0, 0, pad))
        z = z + self.act(zc)

        B_t = self.proj_B(z)
        Delta_t = self.softplus(self.proj_D(z))
        C_w = self.proj_C.weight.unsqueeze(0).expand(z.size(0), -1, -1)
        u = self.proj_U(z)

        y_f = self._scan(u, B_t, C_w, Delta_t)
        y_b = self._scan(torch.flip(u, [1]), torch.flip(B_t, [1]), C_w, torch.flip(Delta_t, [1]))
        y_b = torch.flip(y_b, [1])

        y = self.out_proj(self.act(y_f + y_b)) + residual
        return y



class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
    def forward(self, x):
        return self.ln(x)


def _tokens_to_grid_generic(x, patch_size=None):
    """
    x: (B, N, C). If patch_size is None, infer H=W=sqrt(N).
    If patch_size is int -> (patch_size, patch_size). If tuple -> (H, W).
    """
    B, N, C = x.shape
    if patch_size is None:
        s = int(math.isqrt(N))
        assert s * s == N, f"N={N} is not a perfect square; pass patch_size=(H,W)."
        H = W = s
    elif isinstance(patch_size, int):
        H = W = patch_size
        assert H * W == N, f"patch_size={patch_size} implies N={H*W}, got N={N}"
    else:
        H, W = patch_size
        assert H * W == N, f"patch_size {(H,W)} implies N={H*W}, got N={N}"
    return x.view(B, H, W, C), H, W


def _grid_to_tokens_generic(x):
    # x: (B,H,W,C) -> (B,N,C)
    B, H, W, C = x.shape
    return x.view(B, H * W, C)


# -----------------------------
# Windowed MHSA (generic)
# -----------------------------
class WindowMHSA(nn.Module):
    """
    Windowed MHSA over a (H x W) token grid.
    - dim: embedding dimension
    - num_heads: attention heads
    - window_size: ws (ws x ws windows)
    - patch_size: None | int | (H, W). If None, infer H=W=sqrt(N) at runtime.
    - pad_to_multiple: zero-pad H/W to multiples of ws if needed, then crop back.
    """
    def __init__(self, dim, num_heads=3, window_size=3, patch_size=None, pad_to_multiple=True):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ws = int(window_size)
        self.patch_size = patch_size
        self.pad_to_multiple = pad_to_multiple

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    # ---- shape helpers ----
    def _infer_hw(self, N: int):
        if self.patch_size is None:
            s = int(math.isqrt(N))
            assert s * s == N, f"N={N} is not a perfect square; pass patch_size=(H,W)."
            return s, s
        if isinstance(self.patch_size, int):
            return self.patch_size, self.patch_size
        h, w = self.patch_size
        assert h * w == N, f"patch_size {(h,w)} doesn't match N={N}"
        return h, w

    def _pad_to_ws(self, g):
        # g: (B, H, W, C)
        B, H, W, C = g.shape
        ws = self.ws
        need_h = (ws - (H % ws)) % ws
        need_w = (ws - (W % ws)) % ws

        if (need_h == 0 and need_w == 0) or not self.pad_to_multiple:
            if not self.pad_to_multiple:
                assert H % ws == 0 and W % ws == 0, f"window_size {ws} must divide H={H} and W={W}"
            return g, H, W, 0, 0

        H2 = H + need_h
        W2 = W + need_w
        gp = g.new_zeros(B, H2, W2, C)
        gp[:, :H, :W, :] = g
        return gp, H2, W2, need_h, need_w

    def _partition(self, g):  # g: (B,H,W,C)
        B, H, W, C = g.shape
        ws = self.ws
        x = g.view(B, H // ws, ws, W // ws, ws, C)
        # (B, nH, ws, nW, ws, C) -> (B*nH*nW, ws*ws, C)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)

    def _reverse(self, windows, B, H, W):
        # windows: (nW*B, ws*ws, C) -> (B,H,W,C)
        ws = self.ws
        C = windows.size(-1)
        x = windows.view(B, H // ws, W // ws, ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
        return x

    # ---- main ----
    def forward(self, x):  # x: (B, N, C)
        B, N, C = x.shape
        H, W = self._infer_hw(N)

        # tokens -> grid
        g = x.view(B, H, W, C)                         # (B,H,W,C)

        # pad so H/W are multiples of ws
        gp, Hp, Wp, ph, pw = self._pad_to_ws(g)        # (B,Hp,Wp,C)

        # partition into windows
        w = self._partition(gp)                        # (nW*B, ws*ws, C)

        # QKV + attention
        qkv = self.qkv(w).view(w.shape[0], w.shape[1], 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)                          # (B*, heads, L, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(w.shape[0], w.shape[1], C)
        out = self.proj(out)                           # (nW*B, ws*ws, C)

        # reverse windows -> padded grid
        g_out_pad = self._reverse(out, B, Hp, Wp)      # (B,Hp,Wp,C)

        # crop to original H,W if padded
        if ph or pw:
            g_out = g_out_pad[:, :H, :W, :]
        else:
            g_out = g_out_pad

        # grid -> tokens
        return g_out.reshape(B, N, C)


# -----------------------------
# Shifted-Window MHSA (generic)
# -----------------------------
class ShiftedWindowMHSA(WindowMHSA):
    def __init__(self, dim, num_heads=3, window_size=3, shift_size=None, patch_size=None, pad_to_multiple=True):
        super().__init__(dim, num_heads, window_size, patch_size=patch_size, pad_to_multiple=pad_to_multiple)
        self.ss = shift_size if shift_size is not None else (self.ws // 2)
        assert 0 <= self.ss < self.ws, "shift_size must be in [0, window_size)."

    def forward(self, x):  # x: (B,N,C)
        B, N, C = x.shape
        H, W = self._infer_hw(N)

        # tokens -> grid and pad
        g = x.view(B, H, W, C)                         # (B,H,W,C)
        gp, Hp, Wp, ph, pw = self._pad_to_ws(g)        # (B,Hp,Wp,C)

        # cyclic shift on padded grid
        if self.ss > 0:
            gp = torch.roll(gp, shifts=(-self.ss, -self.ss), dims=(1, 2))

        # window partition
        w = self._partition(gp)                        # (nW*B, ws*ws, C)

        # attention
        qkv = self.qkv(w).view(w.shape[0], w.shape[1], 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(w.shape[0], w.shape[1], C)
        out = self.proj(out)

        # reverse windows -> padded grid
        g_out_pad = self._reverse(out, B, Hp, Wp)

        # reverse cyclic shift
        if self.ss > 0:
            g_out_pad = torch.roll(g_out_pad, shifts=(self.ss, self.ss), dims=(1, 2))

        # crop to original size
        if ph or pw:
            g_out = g_out_pad[:, :H, :W, :]
        else:
            g_out = g_out_pad

        # grid -> tokens
        return g_out.reshape(B, N, C)

# -----------------------------
# Swin-style block/branch
# -----------------------------
class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads=3, window_size=3, shift=False, patch_size=None, pad_to_multiple=True):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        if shift:
            self.attn = ShiftedWindowMHSA(dim, num_heads, window_size,
                                          shift_size=window_size // 2,
                                          patch_size=patch_size,
                                          pad_to_multiple=pad_to_multiple)
        else:
            self.attn = WindowMHSA(dim, num_heads, window_size,
                                   patch_size=patch_size,
                                   pad_to_multiple=pad_to_multiple)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):  # (B,N,C)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class SwinBranch(nn.Module):
    """
    Minimal Swin-ish stack that supports arbitrary square patch sizes.
    - patch: int for H=W=patch
    """
    def __init__(self, dim=126, patch=15, num_heads=3, window_size=3, num_blocks=2, pad_to_multiple=True):
        super().__init__()
        self.patch = int(patch)
        self.dim = dim
        N = self.patch * self.patch
        self.pos_enc = nn.Parameter(torch.randn(1, N, dim) * 0.02)

        blocks = []
        for i in range(num_blocks):
            blocks.append(
                SwinBlock(dim, num_heads, window_size,
                          shift=(i % 2 == 1),
                          patch_size=self.patch,
                          pad_to_multiple=pad_to_multiple)
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):  # x: (B, N, dim) with N == patch*patch
        B, N, C = x.shape
        assert N == self.patch * self.patch, f"Expected N={self.patch*self.patch}, got {N}"
        assert C == self.dim, f"Channel dim mismatch: expected {self.dim}, got {C}"

        x = x + self.pos_enc
        for blk in self.blocks:
            x = blk(x)
        return x

class MTG(nn.Module):
    """
    Multiscale Token Generation using Conv3d over (spectral, H, W).
    Input:  x (B, 1, C, H, W) where C = spectral bands.
    Output: tuple of 3 tensors, each (B, H*W, dim), one per scale.
    - scales: list of 3 kernel tuples (kC, kH, kW), preferably odd.
    - reduce: how to collapse spectral depth C -> 1 map per feature channel:
        'mean'         : plain average over depth (fastest, most lossy)
        'lin_shared'   : learned shared weights over C (tiny params, good default)
        'lin_per_dim'  : learned weights per (dim, C) (more params, best fidelity)
        'se'           : Squeeze-Excite gating over depth, then normalized sum
        'lowrank'      : project depth to rank r, then learned mix to 1
    """
    def __init__(self,
                 in_channels=30,
                 dim=126,
                 scales=[(3,3,3), (5,5,5), (7,7,7)],
                 reduce='lin_shared',
                 lowrank_r=4):
        super().__init__()
        assert len(scales) == 3, "Give me exactly three scales."
        for kC, kH, kW in scales:
            # keep output sizes; odd kernels are strongly recommended
            assert kC > 0 and kH > 0 and kW > 0
        self.dim = dim
        self.C = in_channels
        self.scales = scales
        self.reduce_mode = reduce
        self.lowrank_r = int(lowrank_r)

        # 3 Conv3d blocks with auto-padding
        blocks = []
        for (kC, kH, kW) in scales:
            pad = (kC // 2, kH // 2, kW // 2)
            blocks.append(nn.Sequential(
                nn.Conv3d(1, dim, kernel_size=(kC, kH, kW), padding=pad, bias=False),
                nn.BatchNorm3d(dim),
                nn.GELU()
            ))
        self.scale_convs = nn.ModuleList(blocks)

        # reducers over spectral depth C
        if reduce == 'mean':
            self.reducer = None  # no params
        elif reduce == 'lin_shared':
            # one weight per depth shared across dim
            self.w_shared = nn.Parameter(torch.ones(self.C))
        elif reduce == 'lin_per_dim':
            # separate weights for each feature channel
            self.w_per_dim = nn.Parameter(torch.randn(dim, self.C) * 0.02)
        elif reduce == 'se':
            # sample-adaptive depth gating
            h = max(4, self.C // 4)
            self.se_fc1 = nn.Linear(self.C, h)
            self.se_fc2 = nn.Linear(h, self.C)
        elif reduce == 'lowrank':
            # project C -> r then learned mix
            self.depth_proj = nn.Linear(self.C, self.lowrank_r, bias=False)
            self.mix_r = nn.Parameter(torch.ones(self.lowrank_r))
        else:
            raise ValueError(f"Unknown reduce mode: {reduce}")

    def _reduce_depth(self, f):  # f: (B, dim, C, H, W) -> (B, dim, H, W)
        B, D, C, H, W = f.shape
        rm = self.reduce_mode
        if rm == 'mean':
            return f.mean(dim=2)
        if rm == 'lin_shared':
            w = self.w_shared / (self.w_shared.sum() + 1e-6)
            return (f * w.view(1, 1, C, 1, 1)).sum(dim=2)
        if rm == 'lin_per_dim':
            # einsum: sum over depth with per-dim weights
            return torch.einsum('b d c h w, d c -> b d h w', f, self.w_per_dim)
        if rm == 'se':
            # compute per-sample depth gates, shared across dim and spatially broadcast
            s = f.mean(dim=(1, 3, 4))                       # (B, C)
            g = torch.sigmoid(self.se_fc2(F.relu(self.se_fc1(s))))  # (B, C)
            num = (f * g.view(B, 1, C, 1, 1)).sum(dim=2)
            den = g.view(B, 1, C, 1, 1).sum(dim=2) + 1e-6
            return num / den

        # lowrank: C -> r then mix to 1
        z = torch.einsum('b d c h w, c r -> b d r h w', f, self.depth_proj.weight)  # (B, D, r, H, W)
        m = self.mix_r / (self.mix_r.sum() + 1e-6)
        return (z * m.view(1, 1, -1, 1, 1)).sum(dim=2)

    def forward(self, x):  # x: (B,1,C,H,W), returns 3 tensors (B, H*W, dim)
        B, one, C, H, W = x.shape
        assert one == 1, "Input channels must be 1; use depth as the third axis."
        assert C == self.C, f"in_channels mismatch: expected {self.C}, got {C}"

        outs = []
        for conv in self.scale_convs:
            f = conv(x)                             # (B, dim, C, H, W)
            f2d = self._reduce_depth(f)             # (B, dim, H, W)
            tok = f2d.flatten(2).transpose(1, 2)    # (B, H*W, dim)
            outs.append(tok)
        return tuple(outs)

class AttnPool1D(nn.Module):
    """Tiny attention pool: (B,N,D) -> (B,D) using a learned query."""
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Parameter(torch.randn(dim) * 0.02)

    def forward(self, x):                # x: (B,N,D)
        q = self.q / (x.shape[-1] ** 0.5)
        a = (x * q).sum(-1)              # (B,N)
        a = F.softmax(a, dim=1)
        return (a.unsqueeze(-1) * x).sum(1)  # (B,D)

class SSAA(nn.Module):
    """Scale-Selective Attention Aggregation.
       Fuses 3 scales -> (B,D). Replaces blunt mean with attention pooling.
    """
    def __init__(self, dim, per_channel=True, temperature=1.5, hidden_ratio=0.5, dropout=0.0):
        super().__init__()
        self.per_channel = per_channel
        self.temp = float(temperature)

        self.pool = AttnPool1D(dim)     # use mean if you insist, but this costs almost nothing
        hin = 3 * dim                    # concat [p_s, p_m, p_l]
        hd  = max(16, int(hin * hidden_ratio))

        self.pre_norm  = nn.LayerNorm(dim)
        self.post_norm = nn.LayerNorm(dim)

        # Output 3 scalars or 3*D channel-wise logits
        out_dim = 3 * (dim if per_channel else 1)
        self.gate = nn.Sequential(
            nn.Linear(hin, hd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hd, out_dim)
        )

        # Encourage near-uniform start
        with torch.no_grad():
            for m in self.gate:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, Fs, Fm, Fl):  # each (B,N,D)
        # light pre-norm helps pooling
        Fs = self.pre_norm(Fs)
        Fm = self.pre_norm(Fm)
        Fl = self.pre_norm(Fl)

        ps = self.pool(Fs)   # (B,D)
        pm = self.pool(Fm)
        pl = self.pool(Fl)

        P  = torch.cat([ps, pm, pl], dim=-1)             # (B, 3D)
        logits = self.gate(P) / max(1e-6, self.temp)

        if self.per_channel:
            B, D = ps.shape
            w = F.softmax(logits.view(B, 3, D), dim=1)   # (B,3,D)
            fused = w[:,0,:]*ps + w[:,1,:]*pm + w[:,2,:]*pl  # (B,D)
        else:
            w = F.softmax(logits, dim=-1)                # (B,3)
            fused = w[:,0:1]*ps + w[:,1:2]*pm + w[:,2:3]*pl  # (B,D)

        return self.post_norm(fused)                     # (B,D)


class HybridSwinMambaHSI(nn.Module):
    def __init__(self, in_channels=30, num_classes=16, dim=126, patch=15, mtg_scales=[(3, 3, 3), (5, 5, 5), (7, 7, 7)]):
        super().__init__()
        self.patch=patch
        self.dim=dim

        # self.mtg = MTG(in_channels=in_channels, dim=dim, scales=mtg_scales)
        self.mtg = MTG(in_channels=in_channels, dim=dim,
            scales=mtg_scales,
            reduce='lin_per_dim')
        self.small_swin = SwinBranch(dim=dim, patch=patch, num_heads=4, window_size=3, num_blocks=2)
        self.medium_swin = SwinBranch(dim=dim, patch=patch, num_heads=4, window_size=3, num_blocks=2)
        self.large_swin = SwinBranch(dim=dim, patch=patch, num_heads=4, window_size=3, num_blocks=2)
        self.small_mamba = MambaBlock(d_model=dim, d_state=16, d_conv=2)
        self.medium_mamba = MambaBlock(d_model=dim, d_state=16, d_conv=2)
        self.large_mamba = MambaBlock(d_model=dim, d_state=16, d_conv=2)
        self.ssaa = SSAA(dim)

        self.SSAA_Tokenwise = SSAA(dim+dim)

        self.conv = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, padding=1)
        self.GAP = nn.AvgPool3d(kernel_size=(1, self.patch, self.patch))

        self.classifier = nn.Sequential(
            nn.LayerNorm(dim+dim), nn.Linear(dim+dim, dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim, num_classes)
        )

    def forward(self, x):  # x: (B,1,C,15,15)
        F_small, F_medium, F_large = self.mtg(x)
        small_swin = self.small_swin(F_small)
        medium_swin = self.medium_swin(F_medium)
        large_swin = self.large_swin(F_large)
        small_mamba = self.small_mamba(F_small)
        medium_mamba = self.medium_mamba(F_medium)
        large_mamba = self.large_mamba(F_large)

        small = torch.mul(small_swin,large_mamba)
        medium = torch.mul(medium_swin, small_mamba)
        large = torch.mul(large_swin, medium_mamba)

        F_small = torch.cat([F_small, small], dim=2)
        F_medium = torch.cat([F_medium, medium], dim=2)
        F_large = torch.cat([F_large, large], dim=2)

        fused = self.SSAA_Tokenwise(F_small, F_medium, F_large)
        return self.classifier(fused)
