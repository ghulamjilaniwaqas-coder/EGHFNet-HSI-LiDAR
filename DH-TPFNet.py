#### DH-TPFNet

class SpectralAttention(nn.Module):

    def __init__(self,
                 in_channels,
                 reduction_ratio=8):

        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool3d((1,1,1))

        self.fc = nn.Sequential(
            nn.Linear(
                in_channels,
                in_channels // reduction_ratio
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                in_channels // reduction_ratio,
                in_channels
            ),
            nn.Sigmoid()
        )

    def forward(self,x):

        b,c,d,h,w = x.shape

        y = self.avg_pool(x).view(b,c)

        y = self.fc(y).view(
            b,c,1,1,1
        )

        return x * y

class SpatialAttention(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv = nn.Conv3d(
            1,
            1,
            kernel_size=(1,3,3),
            padding=(0,1,1)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self,x):

        avg_map = torch.mean(
            x,
            dim=1,
            keepdim=True
        )

        attn = self.sigmoid(
            self.conv(avg_map)
        )

        return x * attn

class HypergraphTopologyLearning(nn.Module):

    def __init__(
            self,
            node_dim=64,
            hidden_dim=128):

        super().__init__()

        self.node_proj = nn.Linear(
            node_dim,
            hidden_dim
        )

        self.self_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads=1,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(hidden_dim)

        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
            self,
            nodes,
            incidence):

        B,N,_ = nodes.shape

        H = self.node_proj(nodes)

        hyperedges = torch.matmul(
            incidence.T.unsqueeze(0),
            H
        )

        deg = incidence.sum(0).clamp(min=1)

        hyperedges = hyperedges / deg.view(
            1,-1,1
        )

        attn_out,_ = self.self_attn(
            hyperedges,
            hyperedges,
            hyperedges
        )

        hyperedges = self.norm1(
            hyperedges + attn_out
        )

        node_updates = torch.matmul(
            incidence.unsqueeze(0),
            hyperedges
        )

        node_deg = incidence.sum(1).clamp(min=1)

        node_updates = (
            node_updates /
            node_deg.view(1,-1,1)
        )

        nodes_out = self.norm2(
            H + node_updates
        )

        return nodes_out, hyperedges


class CrossModalHypergraphInteraction(
        nn.Module):

    def __init__(
            self,
            dim=128):

        super().__init__()

        self.h2l = nn.MultiheadAttention(
            dim,
            1,
            batch_first=True
        )

        self.l2h = nn.MultiheadAttention(
            dim,
            1,
            batch_first=True
        )

        self.norm_h = nn.LayerNorm(dim)

        self.norm_l = nn.LayerNorm(dim)

    def forward(
            self,
            h_edges,
            l_edges):

        h_ctx,_ = self.h2l(
            h_edges,
            l_edges,
            l_edges
        )

        l_ctx,_ = self.l2h(
            l_edges,
            h_edges,
            h_edges
        )

        h_edges = self.norm_h(
            h_edges + h_ctx
        )

        l_edges = self.norm_l(
            l_edges + l_ctx
        )

        return h_edges,l_edges

class TopologyConsistencyLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(
            self,
            z_h,
            z_l):

        z_h = F.normalize(
            z_h,
            dim=-1
        )

        z_l = F.normalize(
            z_l,
            dim=-1
        )

        sim = torch.sum(
            z_h * z_l,
            dim=-1
        )

        target = torch.ones_like(sim)

        return F.mse_loss(
            sim,
            target
        )
        
class ContrastiveAlignmentLoss(
        nn.Module):

    def __init__(
            self,
            in_dim=128,
            proj_dim=64,
            tau=0.07):

        super().__init__()

        self.tau = tau

        self.proj = nn.Sequential(
            nn.Linear(
                in_dim,
                proj_dim
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                proj_dim,
                proj_dim
            )
        )

    def forward(
            self,
            z_h,
            z_l):

        h = self.proj(z_h)

        l = self.proj(z_l)

        h = F.normalize(h,dim=1)

        l = F.normalize(l,dim=1)

        logits = torch.matmul(
            h,
            l.T
        ) / self.tau

        labels = torch.arange(
            h.size(0),
            device=h.device
        )

        loss_h = F.cross_entropy(
            logits,
            labels
        )

        loss_l = F.cross_entropy(
            logits.T,
            labels
        )

        return 0.5 * (
            loss_h + loss_l
        )

class TopologyAwareDynamicFusion(
        nn.Module):

    def __init__(
            self,
            feature_dim=128):

        super().__init__()

        self.router = nn.Sequential(
            nn.Linear(
                feature_dim*2,
                128
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                128,
                3
            )
        )

        self.bilinear_proj = nn.Linear(
            feature_dim*feature_dim,
            feature_dim
        )

    def bilinear(
            self,
            h,
            l):

        outer = torch.bmm(
            h.unsqueeze(2),
            l.unsqueeze(1)
        )

        outer = outer.view(
            h.size(0),
            -1
        )

        return self.bilinear_proj(
            outer
        )

    def forward(
            self,
            h,
            l):

        alpha = torch.softmax(
            self.router(
                torch.cat(
                    [h,l],
                    dim=1
                )
            ),
            dim=1
        )

        f1 = h + l

        f2 = h * l

        f3 = self.bilinear(h,l)

        fused = (
            alpha[:,0:1]*f1
            +
            alpha[:,1:2]*f2
            +
            alpha[:,2:3]*f3
        )

        entropy = -(
            alpha *
            torch.log(alpha+1e-8)
        ).sum(1).mean()

        return fused,alpha,entropy

class DH_TPDFNet(nn.Module):

    def __init__(
            self,
            num_classes,
            num_bands):

        super().__init__()

        # =====================================================
        # HSI ENCODER
        # =====================================================

        self.hsi_conv1 = nn.Sequential(
            nn.Conv3d(
                1,
                32,
                kernel_size=(3,3,3),
                padding=1
            ),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            SpectralAttention(32)
        )

        self.hsi_pool1 = nn.MaxPool3d(
            (1,2,2)
        )

        self.hsi_conv2 = nn.Sequential(
            nn.Conv3d(
                32,
                64,
                kernel_size=(3,3,3),
                padding=1
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            SpatialAttention()
        )

        self.hsi_pool2 = nn.MaxPool3d(
            (1,2,2)
        )

        # =====================================================
        # LiDAR ENCODER
        # =====================================================

        self.lidar_conv1 = nn.Sequential(
            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.lidar_pool1 = nn.MaxPool2d(2)

        self.lidar_conv2 = nn.Sequential(
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.lidar_pool2 = nn.MaxPool2d(2)

        # =====================================================
        # TOPOLOGY LEARNING
        # =====================================================

        self.hsi_topology = (
            HypergraphTopologyLearning(
                node_dim=64,
                hidden_dim=128
            )
        )

        self.lidar_topology = (
            HypergraphTopologyLearning(
                node_dim=64,
                hidden_dim=128
            )
        )

        # =====================================================
        # CROSS MODAL INTERACTION
        # =====================================================

        self.cross_modal = (
            CrossModalHypergraphInteraction(
                dim=128
            )
        )

        # =====================================================
        # DYNAMIC FUSION
        # =====================================================

        self.fusion = (
            TopologyAwareDynamicFusion(
                feature_dim=128
            )
        )

        # =====================================================
        # LOSSES
        # =====================================================

        self.topology_loss_fn = (
            TopologyConsistencyLoss()
        )

        self.contrastive_loss_fn = (
            ContrastiveAlignmentLoss(
                in_dim=128
            )
        )

        # =====================================================
        # CLASSIFIER
        # =====================================================

        self.classifier = nn.Sequential(
            nn.Linear(
                128,
                128
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(
                128,
                num_classes
            )
        )

    # =========================================================
    # INCIDENCE MATRICES
    # =========================================================

    # def build_incidence_matrices(
    #         self,
    #         hsi_tokens,
    #         lidar_tokens):

    #     Nh = hsi_tokens.size(1)

    #     Nl = lidar_tokens.size(1)

    #     H_hsi = torch.eye(
    #         Nh,
    #         device=hsi_tokens.device
    #     )

    #     H_lidar = torch.eye(
    #         Nl,
    #         device=lidar_tokens.device
    #     )

    #     return H_hsi, H_lidar
    def build_incidence_matrices(
        self,
        hsi_tokens,
        lidar_tokens):

        H_hsi = build_hsi_hypergraph().to(
        hsi_tokens.device
    )

        H_lidar = build_lidar_hypergraph().to(
        lidar_tokens.device
    )

        return H_hsi,H_lidar
    # =========================================================
    # FORWARD
    # =========================================================

    def forward(
            self,
            hsi,
            lidar):

        B = hsi.size(0)

        # =====================================================
        # HSI ENCODER
        # =====================================================

        hsi = self.hsi_conv1(hsi)

        hsi = self.hsi_pool1(hsi)

        hsi = self.hsi_conv2(hsi)

        hsi = self.hsi_pool2(hsi)

        hsi = hsi.permute(
            0,
            2,
            3,
            4,
            1
        ).contiguous()

        hsi_tokens = hsi.view(
            B,
            -1,
            64
        )

        # =====================================================
        # LiDAR ENCODER
        # =====================================================

        lidar = lidar.view(
            B,
            1,
            PATCH_SIZE,
            PATCH_SIZE
        )

        lidar = self.lidar_conv1(
            lidar
        )

        lidar = self.lidar_pool1(
            lidar
        )

        lidar = self.lidar_conv2(
            lidar
        )

        lidar = self.lidar_pool2(
            lidar
        )

        lidar = lidar.permute(
            0,
            2,
            3,
            1
        ).contiguous()

        lidar_tokens = lidar.view(
            B,
            -1,
            64
        )

        # =====================================================
        # INCIDENCE MATRICES
        # =====================================================

        H_hsi, H_lidar = (
            self.build_incidence_matrices(
                hsi_tokens,
                lidar_tokens
            )
        )

        # =====================================================
        # TOPOLOGY LEARNING
        # =====================================================

        h_nodes, h_edges = (
            self.hsi_topology(
                hsi_tokens,
                H_hsi
            )
        )

        l_nodes, l_edges = (
            self.lidar_topology(
                lidar_tokens,
                H_lidar
            )
        )

        # =====================================================
        # CROSS MODAL INTERACTION
        # =====================================================

        h_edges, l_edges = (
            self.cross_modal(
                h_edges,
                l_edges
            )
        )

        # =====================================================
        # GLOBAL POOLING
        # =====================================================

        z_h = h_nodes.mean(
            dim=1
        )

        z_l = l_nodes.mean(
            dim=1
        )

        # =====================================================
        # TOPOLOGY LOSS
        # =====================================================

        topo_loss = self.topology_loss_fn(
    z_h,
    z_l
)

        # =====================================================
        # CONTRASTIVE LOSS
        # =====================================================

        contrastive_loss = (
            self.contrastive_loss_fn(
                z_h,
                z_l
            )
        )

        # =====================================================
        # FUSION
        # =====================================================

        fused, routing_weights, entropy_loss = self.fusion(
    z_h,
    z_l
)

        # =====================================================
        # CLASSIFICATION
        # =====================================================

        logits = self.classifier(
            fused
        )

        return {

    "logits": logits,

    "topo_loss": topo_loss,

    "contrastive_loss": contrastive_loss,

    "entropy_loss": entropy_loss,

    "encoder_features":
        torch.cat(
            [hsi_tokens.mean(1),
             lidar_tokens.mean(1)],
            dim=1
        ),

    "hypergraph_features":
        torch.cat(
            [z_h,
             z_l],
            dim=1
        ),
    # NEW
    "hsi_hypergraph_features":
        z_h,

    # NEW
    "lidar_hypergraph_features":
        z_l,    
    "fused_features":
        fused,

    "routing_weights":
        routing_weights
    }
