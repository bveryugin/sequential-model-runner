from abc import ABC, abstractmethod


class BackendBase(ABC):

    @abstractmethod
    def start(self, config): ...

    @abstractmethod
    def stop(self): ...

    @abstractmethod
    def health(self) -> bool: ...

    @abstractmethod
    def chat(self, messages, **kwargs) -> str: ...

    def is_alive(self) -> bool:
        """Whether the served model can accept a request right now.

        Backends that own a child process report a dead process as not alive;
        the default falls back to the health endpoint, which is what an
        external daemon (Ollama) can offer.
        """
        return self.health()
