"""ACP peer exercising negotiation before any session or prompt can run."""

import asyncio
import os
from pathlib import Path
import sys

from acp import run_agent

from acp_peer import Peer


# Model discovery does not run in the test's workspace, so it names this directory.
MARKERS = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.cwd()


class ProtocolPeer(Peer):
    async def initialize(self, protocol_version, **kwargs):
        self.cwd = Path.cwd()
        (MARKERS / "peer-pid").write_text(str(os.getpid()), encoding="ascii")
        if self.mode == "missing-version":
            return {"agentCapabilities": {}}
        if self.mode == "invalid-version":
            return {"protocolVersion": "invalid", "agentCapabilities": {}}
        version = {
            "unsupported-version": 999,
            "string-version": str(protocol_version),
            "boolean-version": True,
            "float-version": float(protocol_version),
        }.get(self.mode, protocol_version)
        return {
            "protocolVersion": version,
            "agentCapabilities": {"futureOptionalCapability": True},
        }

    async def new_session(self, cwd, mcp_servers, **kwargs):
        (MARKERS / "session-created").write_text("created", encoding="ascii")
        return await super().new_session(cwd, mcp_servers, **kwargs)


if __name__ == "__main__":
    asyncio.run(run_agent(ProtocolPeer(), use_unstable_protocol=True))
