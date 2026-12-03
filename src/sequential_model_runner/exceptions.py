class ModelRunnerError(Exception):
    pass


class ModelAlreadyLoadedError(ModelRunnerError):
    pass


class NoModelLoadedError(ModelRunnerError):
    pass


class BackendStartError(ModelRunnerError):
    pass


class BackendTimeoutError(ModelRunnerError):
    pass


class InvalidConfigError(ModelRunnerError):
    pass