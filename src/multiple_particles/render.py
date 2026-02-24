from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from vedo import Line, Plotter, Sphere, Text2D

Vec2 = np.ndarray


@dataclass
class RenderConfig:
    """
    Configuration for rendering particle trajectories with vedo.
    """

    window_size: Tuple[int, int] = (1024, 768)
    bg_color: str = "white"
    particle_radius: float = 0.08
    particle_color: str = "dodgerblue"
    goal_radius: float = 0.06
    goal_color: str = "tomato"
    wall_color: str = "black"
    wall_lw: float = 2.0
    trail_color: str = "gray5"
    trail_alpha: float = 0.55
    trail_lw: float = 1.25
    axes: bool = True
    title: str = "Multi-Particle Simulation"
    fps: int = 30


def _to_3d(p: Sequence[float]) -> Tuple[float, float, float]:
    return float(p[0]), float(p[1]), 0.0


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_screenshot(plotter: Plotter, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(output_path))


def _frames_to_gif(frame_paths: Sequence[Path], gif_path: Path, fps: int = 20) -> Path:
    if not frame_paths:
        raise ValueError("No frame paths provided for GIF export.")

    duration_ms = int(1000 / max(fps, 1))
    images = [Image.open(fp).convert("P", palette=Image.ADAPTIVE) for fp in frame_paths]
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    for im in images:
        im.close()
    return gif_path


def _sorted_frame_paths(frames_dir: Path, pattern: str = "frame_*.png") -> list[Path]:
    paths = sorted(frames_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No frames found in {frames_dir} matching {pattern}.")
    return paths


def ffmpeg_encode_mp4(
    frames_dir: str | Path,
    output_mp4: str | Path,
    fps: int = 30,
    pattern: str = "frame_%05d.png",
    overwrite: bool = True,
    crf: int = 18,
    preset: str = "medium",
) -> Path:
    """
    Encode PNG frames into an MP4 using ffmpeg.

    Parameters
    ----------
    frames_dir:
        Directory containing sequentially numbered PNG frames.
    output_mp4:
        Destination video path.
    fps:
        Frame rate.
    pattern:
        ffmpeg input frame pattern, e.g. "frame_%05d.png".
    overwrite:
        Whether to overwrite the output file.
    crf:
        Constant Rate Factor for x264 quality (lower = better quality).
    preset:
        x264 preset speed/quality tradeoff.

    Returns
    -------
    Path to the encoded mp4 file.

    Raises
    ------
    RuntimeError if ffmpeg fails.
    """
    import subprocess

    frames_dir = Path(frames_dir)
    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / pattern),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        preset,
        str(output_mp4),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg encoding failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    return output_mp4


def ffmpeg_encode_from_glob(
    frame_glob: str,
    output_mp4: str | Path,
    fps: int = 30,
    overwrite: bool = True,
    crf: int = 18,
    preset: str = "medium",
) -> Path:
    """
    Encode frames matching an ffmpeg glob pattern into mp4.

    Example
    -------
    frame_glob = "outputs/frames/*.png"
    """
    import subprocess

    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-framerate",
        str(fps),
        "-pattern_type",
        "glob",
        "-i",
        frame_glob,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        preset,
        str(output_mp4),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg glob encoding failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    return output_mp4


def render_simulation_frames(
    trajectories: np.ndarray,
    goals: Optional[np.ndarray] = None,
    walls: Optional[Iterable[Tuple[Vec2, Vec2]]] = None,
    out_dir: str | Path = "outputs/frames",
    file_prefix: str = "frame",
    cfg: Optional[RenderConfig] = None,
    camera: Optional[dict] = None,
    show_progress_text: bool = True,
) -> list[Path]:
    """
    Render a sequence of particle positions to PNG frames using vedo.

    Parameters
    ----------
    trajectories:
        Array of shape (T, N, 2), where T = timesteps and N = number of particles.
    goals:
        Optional array of shape (N, 2) or (1, 2) for shared goal marker(s).
    walls:
        Optional iterable of wall segments: [((x1,y1), (x2,y2)), ...]
    out_dir:
        Directory where frame images are written.
    file_prefix:
        Prefix for frame file names.
    cfg:
        Render configuration.
    camera:
        Optional vedo camera dict.
    show_progress_text:
        If True, overlay current frame info.

    Returns
    -------
    List of rendered frame paths.
    """
    cfg = cfg or RenderConfig()
    out_dir = _ensure_dir(Path(out_dir))

    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError("trajectories must have shape (T, N, 2).")

    T, N, _ = trajectories.shape
    frame_paths: list[Path] = []

    plt = Plotter(
        offscreen=True,
        size=cfg.window_size,
        bg=cfg.bg_color,
        axes=cfg.axes,
    )

    # Draw static walls
    wall_actors = []
    if walls is not None:
        for p1, p2 in walls:
            wall = Line(_to_3d(p1), _to_3d(p2), c=cfg.wall_color, lw=cfg.wall_lw)
            wall_actors.append(wall)
        if wall_actors:
            plt.add(*wall_actors)

    # Draw goals
    goal_actors = []
    if goals is not None:
        goals = np.atleast_2d(goals)
        for g in goals:
            goal_actors.append(Sphere(_to_3d(g), r=cfg.goal_radius, c=cfg.goal_color))
        if goal_actors:
            plt.add(*goal_actors)

    # Initialize particles
    particles = []
    for i in range(N):
        s = Sphere(_to_3d(trajectories[0, i]), r=cfg.particle_radius, c=cfg.particle_color)
        particles.append(s)
    plt.add(*particles)

    if cfg.title:
        plt.add(Text2D(cfg.title, pos="top-center", c="black", s=1.0))

    if camera is not None:
        plt.camera.SetPosition(*camera.get("position", (0, 0, 8)))
        plt.camera.SetFocalPoint(*camera.get("focal_point", (0, 0, 0)))
        plt.camera.SetViewUp(*camera.get("view_up", (0, 1, 0)))

    trail_actors = []
    info_actor = None

    # Render each time step
    for t in range(T):
        # update particle positions
        for i, actor in enumerate(particles):
            actor.pos(_to_3d(trajectories[t, i]))

        # update trails
        for a in trail_actors:
            plt.remove(a)
        trail_actors.clear()

        if t > 0:
            for i in range(N):
                pts = np.column_stack(
                    [trajectories[: t + 1, i, 0], trajectories[: t + 1, i, 1], np.zeros(t + 1)]
                )
                tr = Line(pts, c=cfg.trail_color, alpha=cfg.trail_alpha, lw=cfg.trail_lw)
                trail_actors.append(tr)
            if trail_actors:
                plt.add(*trail_actors)

        if show_progress_text:
            if info_actor is not None:
                plt.remove(info_actor)
            info_actor = Text2D(f"frame {t + 1}/{T}", pos="bottom-right", c="black", s=0.8)
            plt.add(info_actor)

        plt.render()
        out_path = out_dir / f"{file_prefix}_{t:05d}.png"
        _save_screenshot(plt, out_path)
        frame_paths.append(out_path)

    plt.close()
    return frame_paths


def render_and_export(
    trajectories: np.ndarray,
    goals: Optional[np.ndarray] = None,
    walls: Optional[Iterable[Tuple[Vec2, Vec2]]] = None,
    frames_dir: str | Path = "outputs/frames",
    mp4_path: str | Path = "outputs/videos/simulation.mp4",
    gif_path: Optional[str | Path] = None,
    file_prefix: str = "frame",
    cfg: Optional[RenderConfig] = None,
    camera: Optional[dict] = None,
    ffmpeg_crf: int = 18,
    ffmpeg_preset: str = "medium",
) -> dict:
    """
    Convenience pipeline:
      1) render simulation frames with vedo
      2) encode MP4 with ffmpeg
      3) optionally export a GIF with Pillow

    Returns a dictionary with generated artifact paths.
    """
    cfg = cfg or RenderConfig()
    frames = render_simulation_frames(
        trajectories=trajectories,
        goals=goals,
        walls=walls,
        out_dir=frames_dir,
        file_prefix=file_prefix,
        cfg=cfg,
        camera=camera,
    )

    mp4 = ffmpeg_encode_mp4(
        frames_dir=frames_dir,
        output_mp4=mp4_path,
        fps=cfg.fps,
        pattern=f"{file_prefix}_%05d.png",
        overwrite=True,
        crf=ffmpeg_crf,
        preset=ffmpeg_preset,
    )

    result = {"frames_dir": str(Path(frames_dir)), "mp4": str(mp4)}

    if gif_path is not None:
        gif = _frames_to_gif(frames, Path(gif_path), fps=cfg.fps)
        result["gif"] = str(gif)

    return result


def encode_existing_frames(
    frames_dir: str | Path,
    output_mp4: str | Path,
    fps: int = 30,
    file_prefix: str = "frame",
    output_gif: Optional[str | Path] = None,
) -> dict:
    """
    Encode already-rendered frames from disk into MP4 (ffmpeg) and optional GIF (Pillow).
    """
    frames_dir = Path(frames_dir)
    mp4 = ffmpeg_encode_mp4(
        frames_dir=frames_dir,
        output_mp4=output_mp4,
        fps=fps,
        pattern=f"{file_prefix}_%05d.png",
    )

    out = {"mp4": str(mp4)}

    if output_gif is not None:
        frame_paths = _sorted_frame_paths(frames_dir, pattern=f"{file_prefix}_*.png")
        gif = _frames_to_gif(frame_paths, Path(output_gif), fps=fps)
        out["gif"] = str(gif)

    return out
