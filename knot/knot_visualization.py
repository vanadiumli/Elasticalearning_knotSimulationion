from matplotlib import pyplot as plt
import matplotlib.animation as manimation
import numpy as np


def plot_video3D(
    plot_params: dict, video_name: str = "video.mp4", margin: float = 0.2, fps: int = 25
) -> None:
    t = np.array(plot_params["time"])
    positions_over_time = np.array(plot_params["position"])
    directors_over_time = np.array(plot_params["orientation"])

    base_position, base_orientation = [], []
    for p, q in plot_params["base_pose"]:
        base_position.append(p)
        base_orientation.append(q)

    try:
        FFMpegWriter = manimation.writers["ffmpeg"]
        metadata = dict(title="Movie Test", artist="Matplotlib", comment="Movie support!")
        writer = FFMpegWriter(fps=fps, metadata=metadata)
    except Exception:
        PillowWriter = manimation.PillowWriter
        writer = PillowWriter(fps=fps)
        if not video_name.lower().endswith(".gif"):
            base = video_name.rsplit(".", 1)[0]
            video_name = base + ".gif"

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    # Compute global bounds across all frames to avoid object leaving view
    def finite_bounds(arr: np.ndarray) -> tuple[float, float]:
        arr = np.where(np.isfinite(arr), arr, np.nan)
        mn = float(np.nanmin(arr))
        mx = float(np.nanmax(arr))
        if not np.isfinite(mn) or not np.isfinite(mx) or mn == mx:
            mn = float(arr[np.isfinite(arr)][0]) - 1e-6
            mx = float(arr[np.isfinite(arr)][0]) + 1e-6
        return mn, mx

    x_min, x_max = finite_bounds(positions_over_time[:, 0, :])
    y_min, y_max = finite_bounds(positions_over_time[:, 1, :])
    z_min, z_max = finite_bounds(positions_over_time[:, 2, :])
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_zlim(z_min - margin, z_max + margin)  # type: ignore
    ax.set_title("(RGB-Pose: tip-target)")
    ax.view_init(elev=10, azim=-45)  # type: ignore
    ax.set_aspect("equal")
    rod_lines_3d = ax.plot(
        *positions_over_time[0],
        linewidth=3,
    )[0]
    quiver_length = 0.3
    targets_orientation_normal = ax.quiver(
        *base_position[0],
        *base_orientation[0][0],
        color="r",
        length=quiver_length,
    )
    targets_orientation_binormal = ax.quiver(
        *base_position[0],
        *base_orientation[0][1],
        color="g",
        length=quiver_length,
    )
    targets_orientation_tangent = ax.quiver(
        *base_position[0],
        *base_orientation[0][2],
        color="b",
        length=quiver_length,
    )
    elem_positions = 0.5 * (
        positions_over_time[..., 1:] + positions_over_time[..., :-1]
    )
    normal = ax.quiver(
        *elem_positions[0],
        *directors_over_time[0][0],
        color="k",
        alpha=0.5,
        length=quiver_length * 0.8,
    )
    with writer.saving(fig, video_name, dpi=100):
        for time in range(1, len(t) - 1):
            rod_lines_3d.set_xdata(positions_over_time[time][0])
            rod_lines_3d.set_ydata(positions_over_time[time][1])
            rod_lines_3d.set_3d_properties(positions_over_time[time][2])  # type: ignore

            targets_orientation_normal.remove()
            targets_orientation_normal = ax.quiver(
                *base_position[time],
                *base_orientation[time][0],
                color="r",
                length=quiver_length,
            )

            targets_orientation_binormal.remove()
            targets_orientation_binormal = ax.quiver(
                *base_position[time],
                *base_orientation[time][1],
                color="g",
                length=quiver_length,
            )

            targets_orientation_tangent.remove()
            targets_orientation_tangent = ax.quiver(
                *base_position[time],
                *base_orientation[time][2],
                color="b",
                length=quiver_length,
            )

            normal.remove()
            normal = ax.quiver(
                *elem_positions[time],
                *directors_over_time[time][1],
                color="k",
                alpha=0.5,
                length=quiver_length * 0.8,
            )

            writer.grab_frame()
    plt.close(fig)
    print("Video saved as", video_name)
