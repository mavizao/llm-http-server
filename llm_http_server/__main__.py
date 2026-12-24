"""Demo server with the simulated engine: `python -m llm_http_server`.

@package llm_http_server.__main__
@llmdoc For client tests and for working on the web pages without a GPU. Real engines have their own command.
"""

from __future__ import annotations

import argparse
import sys

from .app import add_options, run, options_from
from .contract import OPTIONAL_PARAMETERS, MEDIA_TYPES, STRUCTURED_OUTPUTS, Capabilities, Composition, Brand
from .metrics.linux_readers import LinuxHostReader, AmdSysfsReader
from .mock import SimulatedEngine

DEMO_BRAND = Brand(name="LLM-HTTP-SERVER", letter="L", storage_prefix="llm-http-server",
                   extension_key="x_llm_http_server")


def main(arguments: list[str] | None = None) -> int:
    """Run the demo server.

    @param arguments Command line; None reads `sys.argv`.
    @return Exit code of `run`.
    """
    parser = argparse.ArgumentParser(prog="python -m llm_http_server", allow_abbrev=False,
                                     description="HTTP server with a simulated engine, for demos and client tests.")
    parser.add_argument("--slots", type=int, default=1, metavar="N", help="concurrent requests (default: 1)")
    parser.add_argument("--context", type=int, default=131072, metavar="N",
                        help="context tokens per slot (default: 131072)")
    parser.add_argument("--media", action="store_true", help="accept images, video and scanned PDF files")
    add_options(parser)
    options = parser.parse_args(arguments)
    try:
        capabilities = Capabilities(slots=options.slots, max_context=options.context,
                                    media=frozenset(MEDIA_TYPES if options.media else ()),
                                    parameters=frozenset(OPTIONAL_PARAMETERS), raw_prompt=True, max_logprobs=20,
                                    thinking_history=True, structured_output=frozenset(STRUCTURED_OUTPUTS),
                                    fill_in_middle=True)
    except ValueError as error:
        parser.error(str(error))
    composition = Composition(brand=DEMO_BRAND, engine=SimulatedEngine(capabilities=capabilities),
                              readers=(LinuxHostReader(), AmdSysfsReader()))
    return run(composition, options_from(options))


if __name__ == "__main__":
    sys.exit(main())
