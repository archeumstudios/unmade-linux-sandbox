class UnmadeError(Exception):
    """Base for every expected engine error; the CLI prints these without a traceback."""


class SchemaError(UnmadeError):
    """Data does not match its schema, or the schema itself is unsupported."""


class ContractError(UnmadeError):
    """A mission contract is malformed, unsafe or internally inconsistent."""


class StateError(UnmadeError):
    """An illegal lifecycle transition or operation was requested."""


class PermissionDenied(UnmadeError):
    """The mission contract or engine policy does not allow this action."""


class IntegrityError(UnmadeError):
    """Stored evidence no longer matches its recorded hash."""


class SandboxUnavailable(UnmadeError):
    """No execution boundary exists on this platform; the engine fails closed."""


class ProviderError(UnmadeError):
    def __init__(self, message: str, *, retryable: bool = False, kind: str = "error"):
        super().__init__(message)
        self.retryable = retryable
        self.kind = kind


class Cancelled(UnmadeError):
    pass
