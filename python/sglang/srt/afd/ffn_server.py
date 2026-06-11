"""SGLang AFD FFN Server Entry Point.

Standalone process for running FFN (MoE) computation in AFD mode.
Spawns tp_size worker processes, each running an FFN worker loop.

Usage:
    python -m sglang.srt.afd.ffn_server --model-path /path/to/model \
        --afd-config '{"afd_role": "ffn", "afd_connector": "p2pconnector", "afd_host": "127.0.0.1", "afd_port": 1239, "afd_extra_config": {"afd_size": "4a4f"}}'
"""

import logging
import multiprocessing as mp
import random
import signal
import threading
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _find_available_port(base_port: int) -> int:
    """Find an available port starting from base_port."""
    from sglang.srt.utils import is_port_available

    port = base_port + random.randint(100, 1000)
    while True:
        if is_port_available(port):
            return port
        if port < 60000:
            port += 42
        else:
            port -= 43


def _setup_worker_logging(tp_rank: int) -> logging.Logger:
    """Set up logging for a spawned FFN worker process.

    logging.basicConfig() is a no-op if handlers already exist (e.g. from
    `import torch`).  Use force=True to guarantee our config takes effect.
    """
    logging.basicConfig(
        level=logging.INFO,
        format=f"[FFN tp{tp_rank}] %(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,  # Override handlers added by torch/pynvml imports
    )
    return logging.getLogger(f"ffn_worker_tp{tp_rank}")


def _log_milestone(tp_rank: int, msg: str) -> None:
    logger.debug("[FFN tp%d] %s", tp_rank, msg)


def _configure_afd_nccl_bootstrap_env_for_worker(server_args, tp_rank: int) -> None:
    if getattr(server_args, "afd_config", None) is None:
        return

    from sglang.srt.afd.net_utils import configure_afd_nccl_bootstrap_env

    configure_afd_nccl_bootstrap_env(server_args.afd_config)
    _log_milestone(tp_rank, "AFD NCCL bootstrap env configured before CUDA/NCCL init")


def _run_ffn_worker(
    server_args,
    tp_rank: int,
    gpu_id: int,
    nccl_port: int,
):
    """Entry point for each FFN worker process.

    Each worker:
    1. Initializes torch distributed with its tp_rank
    2. Loads model weights
    3. Initializes P2P connector
    4. Runs the FFN server loop
    """
    worker_logger = _setup_worker_logging(tp_rank)

    try:
        _log_milestone(tp_rank, f"Starting: gpu_id={gpu_id}, nccl_port={nccl_port}")
        _configure_afd_nccl_bootstrap_env_for_worker(server_args, tp_rank)
        torch.cuda.set_device(gpu_id)
        worker_logger.info(
            "FFN worker starting: tp_rank=%d, gpu_id=%d, nccl_port=%d",
            tp_rank,
            gpu_id,
            nccl_port,
        )

        from sglang.srt.afd.ffn_model_runner import FFNModelRunner

        _log_milestone(tp_rank, "Initializing FFNModelRunner...")
        runner = FFNModelRunner(server_args, torch.device("cuda"))

        from sglang.srt.afd.net_utils import afd_debug_timer

        _log_milestone(tp_rank, "init_distributed...")
        with afd_debug_timer(
            "ffn.worker.init_distributed", logger=logger, tp_rank=tp_rank
        ):
            runner.init_distributed(tp_rank=tp_rank, gpu_id=gpu_id, nccl_port=nccl_port)

        _log_milestone(tp_rank, "load_model...")
        with afd_debug_timer("ffn.worker.load_model", logger=logger, tp_rank=tp_rank):
            runner.load_model()

        _log_milestone(tp_rank, "initialize_connector...")
        with afd_debug_timer(
            "ffn.worker.initialize_connector", logger=logger, tp_rank=tp_rank
        ):
            runner.initialize_connector(runner.tp_rank, runner.gpu_id)

        _log_milestone(
            tp_rank, "READY - entering server loop (blocking on recv_dp_metadata)"
        )
        worker_logger.info("FFN worker tp_rank=%d ready, entering server loop", tp_rank)

        # Server loop
        while True:
            dp_metadata_list, is_graph_capturing, is_warmup = (
                runner.connector.recv_dp_metadata_list()
            )

            # Idle signal from ATTN side: None means no work, loop back.
            if dp_metadata_list is None:
                continue

            if is_graph_capturing or is_warmup:
                runner.capture_model(dp_metadata_list, is_warmup=is_warmup)
            else:
                runner.execute_model(dp_metadata_list=dp_metadata_list)
            torch.cuda.synchronize()

    except KeyboardInterrupt:
        _log_milestone(tp_rank, "Shutting down (KeyboardInterrupt)")
        worker_logger.info("FFN worker tp_rank=%d shutting down...", tp_rank)
    except Exception as e:
        _log_milestone(tp_rank, f"ERROR: {e}")
        worker_logger.error(
            "FFN worker tp_rank=%d error: %s", tp_rank, e, exc_info=True
        )
        raise


class AFDFFNServer:
    """AFD FFN Server main class.

    Spawns tp_size worker processes, each running an FFN worker loop
    with its own tp_rank and GPU.
    """

    def __init__(self, server_args):
        self.server_args = server_args
        assert server_args.afd_config is not None
        assert server_args.afd_config.is_ffn_server
        self.worker_procs: list[mp.Process] = []

    def start(self) -> None:
        """Start the AFD FFN server with multi-process workers."""
        tp_size = self.server_args.tp_size

        # Pick a nccl_port for TP distributed init (all workers must use the same port)
        nccl_port = self.server_args.nccl_port
        if nccl_port is None:
            nccl_port = _find_available_port(self.server_args.port)
        logger.info(
            "Starting AFD FFN Server: tp_size=%d, nccl_port=%d", tp_size, nccl_port
        )

        # Spawn one worker process per TP rank
        for tp_rank in range(tp_size):
            gpu_id = (
                self.server_args.base_gpu_id + tp_rank * self.server_args.gpu_id_step
            )
            proc = mp.Process(
                target=_run_ffn_worker,
                args=(self.server_args, tp_rank, gpu_id, nccl_port),
                name=f"FFNWorker-tp{tp_rank}",
                daemon=True,
            )
            proc.start()
            self.worker_procs.append(proc)
            logger.info(
                "Spawned FFN worker: tp_rank=%d, gpu_id=%d, pid=%d",
                tp_rank,
                gpu_id,
                proc.pid,
            )

        # Wait for all worker processes
        try:
            for proc in self.worker_procs:
                proc.join()
        except KeyboardInterrupt:
            logger.info("FFN Server interrupted, terminating workers...")
            for proc in self.worker_procs:
                if proc.is_alive():
                    proc.terminate()
            for proc in self.worker_procs:
                proc.join(timeout=5)


def main(args: Any = None) -> None:
    """Main entry point for AFD FFN server."""
    if args is None:
        import sys

        from sglang.srt.server_args import prepare_server_args

        server_args = prepare_server_args(sys.argv[1:])
    else:
        server_args = args

    # prepare_server_args does not call check_server_args(), so
    # _process_afd_config() has not run yet — afd_config is still a JSON string.
    # Parse it explicitly before creating the server.
    server_args._process_afd_config()
    server_args.check_afd_server_args()

    # Set spawn method for CUDA-safe multiprocessing
    mp.set_start_method("spawn", force=True)

    server = AFDFFNServer(server_args)
    server.start()


if __name__ == "__main__":
    main()
