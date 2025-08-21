import pytest
import torch
from positional_encoder import PositionalEncoder
from embedding import *


def test_positional_encoder_basic():
    pe = PositionalEncoder(embedding_dim=64, seq_len=8)
    # Test non-batched input
    x = torch.zeros(8, 64)
    out = pe(x)
    assert out.shape == (8, 64)
    assert not torch.allclose(out, torch.zeros_like(out))

    # Test batched input
    x_batch = torch.zeros(4, 8, 64)
    out_batch = pe(x_batch)
    assert out_batch.shape == (4, 8, 64)

    # Test device handling
    if torch.cuda.is_available():
        pe_cuda = pe.cuda()
        x_cuda = x.cuda()
        out_cuda = pe_cuda(x_cuda)
        assert out_cuda.device.type == "cuda"


def test_positional_encoder_values():
    pe = PositionalEncoder(embedding_dim=4, seq_len=2, n=100)
    x = torch.zeros(2, 4)
    out = pe(x)

    # Manually calculate expected values
    pos0_expected = [
        torch.sin(torch.tensor(0) / (100 ** (0 / 4))),
        torch.cos(torch.tensor(0) / (100 ** (0 / 4))),
        torch.sin(torch.tensor(0) / (100 ** (2 / 4))),
        torch.cos(torch.tensor(0) / (100 ** (2 / 4))),
    ]
    pos1_expected = [
        torch.sin(torch.tensor(1) / (100 ** (0 / 4))),
        torch.cos(torch.tensor(1) / (100 ** (0 / 4))),
        torch.sin(torch.tensor(1) / (100 ** (2 / 4))),
        torch.cos(torch.tensor(1) / (100 ** (2 / 4))),
    ]

    assert torch.allclose(out[0], torch.tensor(pos0_expected), atol=1e-6)
    assert torch.allclose(out[1], torch.tensor(pos1_expected), atol=1e-6)


def test_feature_extractor():
    extractor = ConvolutionEmbedding(input_channels=2)

    # Test batch input
    x = torch.randn(4, 2, 128)
    out = extractor(x)
    assert out.shape == (4, 64)

    # Test single input
    x_single = torch.randn(2, 128)
    out_single = extractor(x_single.unsqueeze(0))
    assert out_single.shape == (1, 64)

    # Test freezing
    extractor.freeze()
    for param in extractor.parameters():
        assert not param.requires_grad

    extractor.unfreeze()
    for param in extractor.parameters():
        assert param.requires_grad


def test_create_patches():
    # Batched input
    x_batch = torch.randn(3, 2, 1024)
    patches = create_patches(x_batch)
    assert patches.shape == (3, 8, 2, 128)  # 1024/128=8 patches

    # Unbatched input
    x_unbatched = torch.randn(2, 1024)
    patches = create_patches(x_unbatched)
    assert patches.shape == (8, 2, 128)

    # Edge case: exact multiple
    x_edge = torch.randn(2, 1280)
    patches = create_patches(x_edge, patch_size=128)
    assert patches.shape == (10, 2, 128)

    # Non-divisible length (should throw error)
    with pytest.raises(RuntimeError):
        x_bad = torch.randn(2, 1000)
        create_patches(x_bad, patch_size=128)


def test_embedding_module():
    embedder = EmbeddingKAN(input_length=1024)
    embedder.eval()

    # Batched input
    x_batch = torch.randn(5, 2, 1024)
    out_batch = embedder(x_batch)
    assert out_batch.shape == (5, 8, 64)  # 8 patches, 64-dim embedding

    # Unbatched input
    x_unbatched = torch.randn(2, 1024)
    out_unbatched = embedder(x_unbatched)
    assert out_unbatched.shape == (8, 64)

    # Different input length
    embedder_512 = EmbeddingKAN(input_length=512, patch_size=128)
    x_512 = torch.randn(2, 512)
    out_512 = embedder_512(x_512)
    assert out_512.shape == (4, 64)  # 512/64=8 patches

    # Verify positional encoding effect
    features = embedder.feature_extractor(
        create_patches(x_batch).reshape(5 * 8, 2, 128)
    ).view(5, 8, 64)
    encoded = embedder(x_batch)
    assert not torch.allclose(features, encoded)
    assert torch.allclose(encoded - features, embedder.pe.encoding_matrix)


def test_end_to_end():
    # Create dummy data
    dataset = torch.utils.data.TensorDataset(torch.randn(10, 2, 1024))
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)

    model = EmbeddingKAN()

    # Test forward pass
    for batch in loader:
        out = model(batch[0])
        assert out.shape == (2, 8, 64)

        # Test backprop
        loss = out.sum()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None
            assert not torch.isnan(param.grad).any()
        break


def test_device_compatibility():
    embedder = EmbeddingKAN()
    x = torch.randn(2, 1024)

    if torch.cuda.is_available():
        embedder_cuda = embedder.cuda()
        x_cuda = x.cuda()
        out_cuda = embedder_cuda(x_cuda)
        assert out_cuda.device.type == "cuda"
        assert out_cuda.shape == (8, 64)


if __name__ == "__main__":
    test_positional_encoder_basic()
    test_positional_encoder_values()
    test_feature_extractor()
    test_create_patches()
    test_embedding_module()
    test_end_to_end()
    test_device_compatibility()

    print("All tests passed!")
