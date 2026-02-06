#!/usr/bin/env python3
"""
快速测试脚本：验证消融实验框架的修复

这个脚本会：
1. 测试 SimpleGCNEncoder 的维度
2. 测试 GMAEModel 的各个变体
3. 验证前向传播是否正常
"""

import torch
import torch.nn as nn
from model.autoencoder_graphsage_denosing_ablation import SimpleGCNEncoder, GMAEModel
from utils.config import build_args
import dgl

def test_simple_gcn_encoder():
    """测试 SimpleGCNEncoder 的维度"""
    print("\n" + "="*80)
    print("测试 SimpleGCNEncoder")
    print("="*80)
    
    # 参数
    n_dim = 8
    hidden_dim = 96
    n_layers = 3
    
    # 创建编码器
    encoder = SimpleGCNEncoder(
        n_dim=n_dim,
        e_dim=4,
        hidden_dim=hidden_dim,
        out_dim=hidden_dim,
        n_layers=n_layers,
        activation="prelu",
        feat_drop=0.1,
        negative_slope=0.1,
        norm=None
    )
    
    # 创建虚拟输入
    x = torch.randn(100, n_dim)
    g = dgl.graph((torch.arange(100), torch.arange(100)))
    
    # 前向传播
    output, all_hidden = encoder(g, x, return_hidden=True)
    
    print(f"✓ 输入维度: {x.shape}")
    print(f"✓ 输出维度: {output.shape}")
    print(f"✓ 隐藏层数: {len(all_hidden)}")
    print(f"✓ 每层维度: {[h.shape for h in all_hidden]}")
    
    # 验证维度
    assert output.shape == (100, hidden_dim), f"输出维度错误: {output.shape}"
    assert len(all_hidden) == n_layers, f"隐藏层数错误: {len(all_hidden)}"
    
    # 拼接维度
    concat_output = torch.cat(all_hidden, dim=1)
    print(f"✓ 拼接后维度: {concat_output.shape}")
    assert concat_output.shape == (100, hidden_dim * n_layers), f"拼接维度错误: {concat_output.shape}"
    
    print("\n✅ SimpleGCNEncoder 测试通过！")
    return True

def test_gmae_model_variants():
    """测试 GMAEModel 的各个变体"""
    print("\n" + "="*80)
    print("测试 GMAEModel 变体")
    print("="*80)
    
    # 参数
    args = build_args()
    args.dataset = 'trace'
    args.n_dim = 8
    args.e_dim = 4
    args.num_hidden = 96
    args.num_layers = 3
    args.mask_rate = 0.3
    args.alpha_l = 2
    args.negative_slope = 0.1
    
    variants = [
        ('full', True, True),
        ('no_denoising', True, False),
        ('no_graphsage', False, True),
        ('baseline', False, False),
    ]
    
    for variant_name, use_graphsage, use_denoising in variants:
        print(f"\n测试变体: {variant_name}")
        print(f"  GraphSAGE: {use_graphsage}, Denoising: {use_denoising}")
        
        # 设置参数
        args.use_graphsage = use_graphsage
        args.use_denoising = use_denoising
        
        try:
            # 创建模型
            from model.autoencoder_graphsage_denosing_ablation import build_model
            model = build_model(args)
            
            # 创建虚拟图
            num_nodes = 100
            num_edges = 200
            src = torch.randint(0, num_nodes, (num_edges,))
            dst = torch.randint(0, num_nodes, (num_edges,))
            g = dgl.graph((src, dst), num_nodes=num_nodes)
            
            # 添加节点特征和边特征
            g.ndata['attr'] = torch.randn(num_nodes, args.n_dim)
            g.edata['attr'] = torch.randn(num_edges, args.e_dim)
            
            # 前向传播
            loss = model(g)
            
            print(f"  ✓ 模型创建成功")
            print(f"  ✓ 前向传播成功")
            print(f"  ✓ 损失值: {loss.item():.6f}")
            
            assert loss.item() > 0, f"损失值异常: {loss.item()}"
            assert not torch.isnan(loss), "损失值为 NaN"
            
            print(f"  ✅ {variant_name} 测试通过！")
            
        except Exception as e:
            print(f"  ❌ {variant_name} 测试失败！")
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    print("\n✅ 所有变体测试通过！")
    return True

def test_dimension_consistency():
    """测试维度一致性"""
    print("\n" + "="*80)
    print("测试维度一致性")
    print("="*80)
    
    args = build_args()
    args.dataset = 'trace'
    args.n_dim = 8
    args.e_dim = 4
    args.num_hidden = 96
    args.num_layers = 3
    args.mask_rate = 0.3
    args.alpha_l = 2
    args.negative_slope = 0.1
    
    # 测试 GraphSAGE 变体
    print("\n测试 GraphSAGE 变体的维度:")
    args.use_graphsage = True
    args.use_denoising = True
    
    from model.autoencoder_graphsage_denosing_ablation import build_model
    model_graphsage = build_model(args)
    
    # 检查 encoder_to_decoder 的输入维度
    encoder_to_decoder_in = model_graphsage.encoder_to_decoder.in_features
    print(f"  encoder_to_decoder 输入维度: {encoder_to_decoder_in}")
    print(f"  期望维度: {args.num_hidden}")
    assert encoder_to_decoder_in == args.num_hidden, "GraphSAGE 维度错误"
    print(f"  ✓ GraphSAGE 维度正确")
    
    # 检查 edge_recon_fc 的输入维度
    edge_recon_in = model_graphsage.edge_recon_fc[0].in_features
    print(f"  edge_recon_fc 输入维度: {edge_recon_in}")
    print(f"  期望维度: {args.num_hidden * 2}")
    assert edge_recon_in == args.num_hidden * 2, "GraphSAGE edge_recon_fc 维度错误"
    print(f"  ✓ GraphSAGE edge_recon_fc 维度正确")
    
    # 测试 SimpleGCN 变体
    print("\n测试 SimpleGCN 变体的维度:")
    args.use_graphsage = False
    args.use_denoising = True
    
    model_gcn = build_model(args)
    
    # 检查 encoder_to_decoder 的输入维度
    encoder_to_decoder_in = model_gcn.encoder_to_decoder.in_features
    print(f"  encoder_to_decoder 输入维度: {encoder_to_decoder_in}")
    print(f"  期望维度: {args.num_hidden * args.num_layers}")
    assert encoder_to_decoder_in == args.num_hidden * args.num_layers, "SimpleGCN 维度错误"
    print(f"  ✓ SimpleGCN 维度正确")
    
    # 检查 edge_recon_fc 的输入维度
    edge_recon_in = model_gcn.edge_recon_fc[0].in_features
    print(f"  edge_recon_fc 输入维度: {edge_recon_in}")
    print(f"  期望维度: {args.num_hidden * args.num_layers * 2}")
    assert edge_recon_in == args.num_hidden * args.num_layers * 2, "SimpleGCN edge_recon_fc 维度错误"
    print(f"  ✓ SimpleGCN edge_recon_fc 维度正确")
    
    print("\n✅ 维度一致性测试通过！")
    return True

def main():
    """主函数"""
    print("\n" + "="*80)
    print("消融实验框架 - 修复验证测试")
    print("="*80)
    
    try:
        # 运行测试
        test1 = test_simple_gcn_encoder()
        test2 = test_gmae_model_variants()
        test3 = test_dimension_consistency()
        
        if test1 and test2 and test3:
            print("\n" + "="*80)
            print("✅ 所有测试通过！修复成功！")
            print("="*80)
            print("\n现在可以运行完整的消融实验：")
            print("  python run_ablation_study.py")
            return 0
        else:
            print("\n" + "="*80)
            print("❌ 某些测试失败！请检查修复。")
            print("="*80)
            return 1
            
    except Exception as e:
        print(f"\n❌ 测试过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    exit(main())

