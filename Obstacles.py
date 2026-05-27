import matplotlib.patches as patches


class Obstacles:
    def __init__(self):
        self.obstacles = []

    def add_rectangle(
        self, x, y, width, height, color="gray", linewidth=1.5, label=None, is_obs=True
    ):
        rect = patches.Rectangle(
            (x, y),
            width,
            height,
            fill=(True if color is not None else False),
            facecolor=color,
            edgecolor="black",
            linewidth=linewidth,
            alpha=0.9,
        )

        self.obstacles.append(
            {"shape": rect, "type": "rect", "obs": is_obs, "label": label}
        )

    def add_circle(self, x, y, radius, color="red", label=None, is_obs=True):
        circle = patches.Circle(
            (x, y),
            radius,
            facecolor=color,
            edgecolor="darkred",
            linewidth=1.5,
            alpha=0.8,
        )

        self.obstacles.append(
            {"shape": circle, "type": "circle", "obs": is_obs, "label": label}
        )

    def draw_all(self, ax):
        for obs in self.obstacles:
            if obs["shape"] not in ax.patches:
                ax.add_patch(obs["shape"])

            if obs["label"] is not None:

                if obs["type"] == "circle":
                    x, y = obs["shape"].get_center()
                elif obs["type"] == "rect":
                    x, y = obs["shape"].get_xy()
                draw_label(ax, x, y, obs["label"])


def draw_label(ax, x, y, text, dir="horizontal"):
    ax.text(
        x,
        y,
        text,
        fontsize=10,
        fontweight="bold",
        va="center",
        ha="center",
        color="black",
        alpha=0.7,
    )
