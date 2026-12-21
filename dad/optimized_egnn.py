"""Instance-local inference optimization for the frozen LinkerPosUpdate denoiser."""
import torch, types
from torch_scatter import scatter_sum


def optimize(model):
    if model.training:
        raise ValueError("eval mode required")
    # Only rows that move linker atoms contribute to the masked position update.
    old = model.net.forward

    def net(pos, h, z, edges, mask, nt, et):
        idx = mask[edges[0]].nonzero().flatten()
        for block in model.net.pos_blocks:
            block.idx = idx
        return old(pos, h, z, edges, mask, nt, et)

    model.net.forward = net

    def pos(self, h, z, edges, vec, d, t):
        ix = self.idx
        i, j = edges[:, ix]
        f = self.left_lin_edge(h)[i] * self.right_lin_edge(h)[j]
        w = self.edge_lin(z[ix], f, t[ix])
        return scatter_sum(
            w * vec[ix] / (1 + d[ix, None]), i, dim=0, dim_size=h.size(0)
        )

    for block in model.net.pos_blocks:
        block.forward = types.MethodType(pos, block)

    def edge(self, b, edges, h, t):
        n = len(h)
        i, j = edges
        # Project node features once per atom before gathering along edges.
        def agg(ff, i, j):
            z = ff.inter_module(ff.bond_linear(b) * ff.node_linear(h)[i])
            if ff.use_gate:
                z = z * torch.sigmoid(ff.gate(torch.cat([b, h[i], t], dim=-1)))
            return scatter_sum(z, j, dim=0, dim_size=n)[i]

        z = (
            agg(self.bond_ffn_left, i, j)
            + agg(self.bond_ffn_right, j, i)
            + self.node_ffn_left(h)[i]
            + self.node_ffn_right(h)[j]
            + self.self_ffn(b)
        )
        return self.out_transform(self.act(self.layer_norm(z)))

    for block in model.net.edge_blocks:
        block.forward = types.MethodType(edge, block)
