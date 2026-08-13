#!/usr/bin/env python3
"""Content-blind TCP forwarder for macOS LAN and hotspot access.

The native inference API remains loopback-only. This process uses Apple's
system Python—which can be allowed by the macOS application firewall—to expose
HTTP and WebSocket traffic on the venue port without inspecting or logging it.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ssl


async def relay(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    try:
        while data := await reader.read(65_536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass


async def handle_connection(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    target_host: str,
    target_port: int,
) -> None:
    try:
        target_reader, target_writer = await asyncio.open_connection(
            target_host,
            target_port,
        )
    except OSError:
        client_writer.close()
        await client_writer.wait_closed()
        return
    tasks = {
        asyncio.create_task(relay(client_reader, target_writer)),
        asyncio.create_task(relay(target_reader, client_writer)),
    }
    done, pending = await asyncio.wait(
        tasks,
        return_when=asyncio.FIRST_COMPLETED,
    )
    for task in pending:
        task.cancel()
    await asyncio.gather(*done, *pending, return_exceptions=True)
    for writer in (client_writer, target_writer):
        writer.close()
        with contextlib.suppress(ConnectionError):
            await writer.wait_closed()


async def serve(args: argparse.Namespace) -> None:
    plain_server = await asyncio.start_server(
        lambda reader, writer: handle_connection(
            reader,
            writer,
            args.target_host,
            args.target_port,
        ),
        args.listen_host,
        args.listen_port,
        reuse_address=True,
    )
    servers = [plain_server]
    if args.tls_cert and args.tls_key:
        tls_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_context.minimum_version = ssl.TLSVersion.TLSv1_2
        tls_context.load_cert_chain(args.tls_cert, args.tls_key)
        tls_server = await asyncio.start_server(
            lambda reader, writer: handle_connection(
                reader,
                writer,
                args.target_host,
                args.target_port,
            ),
            args.listen_host,
            args.tls_port,
            reuse_address=True,
            ssl=tls_context,
        )
        servers.append(tls_server)

    try:
        await asyncio.gather(*(server.serve_forever() for server in servers))
    finally:
        for server in servers:
            server.close()
        await asyncio.gather(*(server.wait_closed() for server in servers))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=8000)
    parser.add_argument("--tls-port", type=int, default=8443)
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    parser.add_argument("--target-host", default="127.0.0.1")
    parser.add_argument("--target-port", type=int, default=8780)
    asyncio.run(serve(parser.parse_args()))


if __name__ == "__main__":
    main()
