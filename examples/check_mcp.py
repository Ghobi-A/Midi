"""Exercise the installed MCP server through the SDK's stdio client."""

import asyncio
import sys
from base64 import b64decode

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from creative_audio_lab.api import read_midi


async def check():
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "creative_audio_lab.mcp_server"]
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        tools = await client.list_tools()
        assert {tool.name for tool in tools.tools} == {"generate", "analyze", "edit"}
        result = await client.call_tool("generate", {"prompt": "quiet piano", "bars": 2})
        assert not result.isError, result.content
        generated = result.structuredContent
        events = generated["events"]
        tracks, _ = read_midi(b64decode(generated["midi_base64"]))
        assert len(events) == len(tracks["melody"])
        analysis = await client.call_tool("analyze", {"events": events})
        assert analysis.structuredContent["note_count"] == len(events)
        edited = await client.call_tool("edit", {"events": events, "semitones": 2})
        parts, _ = read_midi(b64decode(edited.structuredContent["midi_base64"]))
        assert [n.pitch for n in next(iter(parts.values()))] == [
            event["pitch"] + 2 for event in events
        ]
        invalid = await client.call_tool("edit", {"events": events, "semitones": 128})
        assert invalid.isError
        print("MCP stdio generation, analysis, editing and range rejection passed.")


if __name__ == "__main__":
    asyncio.run(check())
