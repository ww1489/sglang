"""Factory for creating AFD connectors."""

import importlib
import logging
from collections.abc import Callable

from .base import AFDConnectorBase

logger = logging.getLogger(__name__)


class AFDConnectorFactory:
    _registry: dict[str, Callable[[], type[AFDConnectorBase]]] = {}

    @classmethod
    def register_connector(
        cls, name: str, module_path: str, class_name: str
    ) -> None:
        if name in cls._registry:
            raise ValueError(f"Connector '{name}' is already registered.")

        def loader() -> type[AFDConnectorBase]:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)

        cls._registry[name] = loader

    @classmethod
    def create_connector(
        cls, rank: int, local_rank: int, config
    ) -> AFDConnectorBase:
        afd_config = config.afd_config
        connector_name = afd_config.afd_connector
        if connector_name not in cls._registry:
            raise ValueError(f"Unsupported connector type: {connector_name}")
        connector_cls = cls._registry[connector_name]()
        assert issubclass(connector_cls, AFDConnectorBase)
        return connector_cls(rank, local_rank, config)

    @classmethod
    def get_connector_class(cls, connector_name: str) -> type[AFDConnectorBase]:
        if connector_name not in cls._registry:
            raise ValueError(f"Unsupported connector type: {connector_name}")
        return cls._registry[connector_name]()


AFDConnectorFactory.register_connector(
    "p2pconnector",
    "sglang.srt.afd.connector.p2p_connector",
    "P2PAFDConnector",
)

AFDConnectorFactory.register_connector(
    "dummy",
    "sglang.srt.afd.connector.dummy_connector",
    "DummyAFDConnector",
)
