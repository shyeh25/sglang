"""Unit tests for --hicache-load-block-quota on the MHA host pool's per-layer
load-back."""

import logging
import unittest
from unittest.mock import patch

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import mha as mha_host
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.server_args import prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _restore_root_logger(handlers, level):
    root = logging.getLogger()
    root.handlers = handlers
    root.setLevel(level)


def _copy_one_layer(
    *, k_cache_dst, v_cache_dst, k_cache_src, v_cache_src, indices_dst, indices_src, **_
):
    k_cache_dst[indices_dst] = k_cache_src[indices_src].to(k_cache_dst.dtype)
    v_cache_dst[indices_dst] = v_cache_src[indices_src].to(v_cache_dst.dtype)


class TestHiCacheLoadBlockQuota(CustomTestCase):
    """The per-layer load-back kernel gets --hicache-load-block-quota; unset,
    it gets None, which keeps the kernel's own default."""

    LAYERS = 2

    def setUp(self):
        # prepare_server_args reconfigures the root logger.
        root = logging.getLogger()
        self.addCleanup(_restore_root_logger, list(root.handlers), root.level)

    def _host(self, layout):
        device = MHATokenToKVPool(
            size=15,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=self.LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )
        host = MHATokenToKVPoolHost(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=2,
            layout=layout,
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
            write_back_staging=device.hicache_write_back_staging,
        )
        # The JIT kernel is CUDA-only; its stand-in below does the same copy.
        host.can_use_jit = True
        return device, host

    def _load_layer(self, layout, quota):
        override = rc.get_context().override_server_args(hicache_load_block_quota=quota)
        override.install()
        self.addCleanup(override.restore)
        device, host = self._host(layout)
        for buffer in host.kv_buffer:
            buffer.copy_(torch.randn_like(buffer, dtype=torch.float32))
        host_indices = torch.tensor([2, 3, 6, 7])
        device_indices = torch.tensor([4, 5, 8, 9])
        quotas = []

        def kernel(**kwargs):
            quotas.append(kwargs["block_quota"])
            _copy_one_layer(**kwargs)

        with patch.object(mha_host, "jit_transfer_hicache_one_layer", kernel):
            host.load_to_device_per_layer(
                device, host_indices, device_indices, layer_id=1, io_backend="kernel"
            )
        for device_buffer, host_buffer in zip(
            (device.k_buffer[1], device.v_buffer[1]), host.kv_buffer
        ):
            # layer_first is [layer, slot, ...], page_first [slot, layer, ...].
            rows = (
                host_buffer[1, host_indices]
                if layout == "layer_first"
                else host_buffer[host_indices, 1]
            )
            torch.testing.assert_close(device_buffer[device_indices], rows)
        return quotas

    def test_load_back_passes_the_quota(self):
        for layout in ("layer_first", "page_first"):
            for quota in (None, 4):
                with self.subTest(layout=layout, quota=quota):
                    self.assertEqual(self._load_layer(layout, quota), [quota])

    def test_flag_parses_and_defaults_to_unset(self):
        server_args = prepare_server_args(
            ["--model-path", "dummy", "--hicache-load-block-quota", "4"]
        )
        self.assertEqual(server_args.hicache_load_block_quota, 4)
        server_args = prepare_server_args(["--model-path", "dummy"])
        self.assertIsNone(server_args.hicache_load_block_quota)


if __name__ == "__main__":
    unittest.main()
