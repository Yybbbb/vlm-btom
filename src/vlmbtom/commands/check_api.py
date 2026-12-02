"""Send one short connectivity probe to the configured endpoint."""
import argparse

from vlmbtom.config import load_settings
from vlmbtom.vlm.client import DEFAULT_THINKING, SAMPLING_PARAMETERS, VLMClient

PROBE_OUTPUT_TOKENS = 8


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    settings = load_settings()
    print(settings.banner("none"), flush=True)
    client = VLMClient(settings)
    try:
        reply = client._request("/chat/completions", dict(
            model=settings.model, messages=[dict(role="user", content="What is two plus two?")],
            max_tokens=PROBE_OUTPUT_TOKENS, enable_thinking=DEFAULT_THINKING, **SAMPLING_PARAMETERS), retries=0)
        status = "ok" if reply["choices"][0]["message"]["content"].strip() else "empty reply"
    except (ConnectionError, TimeoutError, RuntimeError) as error:
        status = " ".join(str(error).splitlines())
    except (KeyError, IndexError, AttributeError, TypeError, ValueError):
        status = "invalid completion"
    print(status, flush=True)
    return int(status != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
