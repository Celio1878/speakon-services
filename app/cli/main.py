"""Typer CLI entry point for SpeakOn Services."""

import typer
import uvicorn

from app.cli.doctor import main as run_doctor
from app.core.config import get_settings

cli = typer.Typer(name="speakon", help="SpeakOn local-first orchestrator CLI.", no_args_is_help=True)


@cli.command()
def doctor(
    skip_docker_gpu: bool = typer.Option(False, "--skip-docker-gpu", help="Skip Docker CUDA container test."),
) -> None:
    """Verify local toolchain, CUDA, Ollama model tags, and Hugging Face cache."""
    exit_code = run_doctor(skip_docker_gpu=skip_docker_gpu)
    raise typer.Exit(code=exit_code)


@cli.command()
def serve(
    lan: bool = typer.Option(False, "--lan", help="Bind 0.0.0.0 for paired mobile LAN access."),
    port: int | None = typer.Option(None, "--port", help="Override HTTP listen port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """Start the FastAPI orchestrator."""
    settings = get_settings()
    bind_host = "0.0.0.0" if lan else settings.host
    listen_port = port or settings.port
    if lan:
        typer.echo("LAN mode enabled (0.0.0.0): non-loopback requests require paired-device auth.")
    uvicorn.run("app.main:app", host=bind_host, port=listen_port, reload=reload)


if __name__ == "__main__":
    cli()
