# Lazy exports: `from task_verifier.client import VerifierClient` must NOT pull
# in torch, so callers' packages only need rclpy.
__all__ = ["TaskVerifier", "VerificationResult", "default_model_path",
           "VerifierClient", "VerifyOutcome"]


def __getattr__(name):
    if name in ("TaskVerifier", "VerificationResult", "default_model_path"):
        from . import verifier
        return getattr(verifier, name)
    if name in ("VerifierClient", "VerifyOutcome"):
        from . import client
        return getattr(client, name)
    raise AttributeError(name)
